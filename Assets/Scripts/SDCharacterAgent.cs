
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Sensors;
using Unity.MLAgents.Actuators;

[DefaultExecutionOrder(-50)]
public class SDCharacterAgent : Agent
{
    [Header("References")]
    [SerializeField]
    private SDCharacterController controller;

    [SerializeField]
    private CharacterReset characterReset;

    [SerializeField]
    private Rigidbody torso;

    [Header("Contact Sensors")]
    [SerializeField] private ContactSensor headSensor;
    [SerializeField] private ContactSensor torsoSensor;
    [SerializeField] private ContactSensor leftFootSensor;
    [SerializeField] private ContactSensor rightFootSensor;

    [Header("Episode Settings")]
    [Min(0f)]
    [SerializeField] private float dropHeight = 0.02f;

    [SerializeField] private float targetStandingTime = 5f;
    [SerializeField] private float maxEpisodeTime = 8f;

    [Header("Success Conditions")]
    [SerializeField] private float maxStableTilt = 12f;
    [SerializeField] private float minStandingHeight = 0.85f;
    [SerializeField] private float maxStableSpeed = 0.25f;
    [SerializeField] private float maxStableAngularSpeed = 0.5f;

    [Header("Standalone ONNX Policy")]
    [SerializeField] private bool useOnnxPolicy = false;
    [SerializeField] private LandingInference landingInference;

    [Header("Debug")]
    [SerializeField] private bool randomActions = false;
    [SerializeField] private bool logEpisodes = true;

    [SerializeField] private float standingTime;
    [SerializeField] private float elapsedTime;
    [SerializeField] private float currentTilt;
    [SerializeField] private bool isStable;

    [Header("Reward Configuration")]
    [SerializeField] private bool useRewardV2 = false;

    [SerializeField]
    private CenterOfMassTracker comTracker;

    [Header("Reward V2 Parameters")]
    [SerializeField] private float uprightSigma = 15f;
    [SerializeField] private float linearSigma = 0.35f;
    [SerializeField] private float angularSigma = 0.75f;

    [SerializeField] private float balanceSigma = 0.10f;
    [SerializeField] private float safeMargin = 0.03f;

    private readonly float[] actionBuffer = new float[6];

    private float initialX;
    private bool hasAction;

    private float demoMaxStanding;
    private LandingDemoUI demoUI;

    public float DemoStandingTime => standingTime;
    public float DemoTargetStandingTime => targetStandingTime;
    public float DemoElapsedTime => elapsedTime;
    public float DemoInitialTilt => characterReset.LastInitialTilt;
    public float DemoReward => GetCumulativeReward();
    public bool DemoIsStable => isStable;

    // Only called by the standalone demo, before the normal reset.
    public void ConfigureDemo(float height, float headPercent, bool randomTilt,
                              float tilt, int seed, bool ppo, Rigidbody head)
    {
        if (head == null || head == torso)
            throw new System.InvalidOperationException("Assign the Head Rigidbody in LandingDemoUI.");
        if (ppo && landingInference == null)
            throw new System.InvalidOperationException("Assign LandingInference in SDCharacterAgent.");
        float otherMass = 0f;
        bool foundHead = false, foundTorso = false;
        foreach (Rigidbody rb in characterReset.GetComponentsInChildren<Rigidbody>())
        {
            if (rb == head) foundHead = true;
            else if (rb == torso) foundTorso = true;
            else otherMass += rb.mass;
        }
        if (!foundHead || !foundTorso || Mathf.Abs(otherMass - 4.4f) > 0.001f)
            throw new System.InvalidOperationException("Expected Head, Torso and 4.4 kg of other bodies.");
        float headMass = headPercent / 10f;
        float torsoMass = 10f - otherMass - headMass;
        if (!Mathf.Approximately(head.mass, headMass)) head.mass = headMass;
        if (!Mathf.Approximately(torso.mass, torsoMass)) torso.mass = torsoMass;
        dropHeight = height;
        useOnnxPolicy = ppo;
        randomActions = false;
        characterReset.ConfigureDemoTilt(randomTilt, tilt, seed);
        successCount = 0;
        failureCount = 0;
    }

    // User requested a fresh run. The abandoned episode is NOT a scored result.
    public void RestartDemoEpisode()
    {
        if (demoUI == null || !demoUI.isActiveAndEnabled) return;
        hasAction = false;
        EpisodeInterrupted();
    }

    private int successCount;
    private int failureCount;

    private Vector3 TorsoVelocity
    {
        get
        {
#if UNITY_6000_0_OR_NEWER
            return torso.linearVelocity;
#else
            return torso.velocity;
#endif
        }
    }

    // Experiment-only launch configuration. No flag = original behavior.
    [System.Serializable]
    private sealed class ExperimentConfig
    {
        public int seed;
        public float tilt;
        public float height;
        public float head_percent;
        public float standing_time;
        public float max_episode_time;
        public string protocol;
    }

    [System.Serializable]
    private sealed class ExperimentReport
    {
        public ExperimentConfig applied;
        public string scene;
        public float fixed_dt, head_mass, torso_mass, total_mass, first_reset_height, first_reset_tilt;
        public int decision_period, max_step, default_solver_iterations;
        public float[] spring, damper, min_limit, max_limit;
        public int[] solver_iterations;
        public bool reward_v2;
        public float[] stability, reward_parameters;
    }

    private bool experimentConfigured;
    private ExperimentReport pendingExperimentReport;
    private string experimentReportPath;

    private static void ExperimentRequire(bool ok, string message)
    {
        if (!ok) throw new System.InvalidOperationException("Experiment: " + message);
    }

    private void ConfigureExperimentOnce()
    {
        if (experimentConfigured) return;
        string[] args = System.Environment.GetCommandLineArgs();
        int index = System.Array.IndexOf(args, "--sd-experiment-config");
        if (index < 0) { experimentConfigured = true; return; }
        ExperimentRequire(index + 1 < args.Length, "missing config file");
        string path = args[index + 1];
        var cfg = JsonUtility.FromJson<ExperimentConfig>(System.IO.File.ReadAllText(path));
        ExperimentRequire(cfg != null && cfg.protocol == "sdlanding-v2", "invalid protocol");
        ExperimentRequire(UnityEngine.SceneManagement.SceneManager.GetActiveScene().name == "TrainingScene", "launch TrainingScene only");
        ExperimentRequire(demoUI == null || !demoUI.isActiveAndEnabled, "disable LandingDemoUI");
        var behavior = GetComponent<Unity.MLAgents.Policies.BehaviorParameters>();
        var requester = GetComponent<DecisionRequester>();
        ExperimentRequire(behavior != null && behavior.BehaviorType == Unity.MLAgents.Policies.BehaviorType.Default, "Behavior Type must be Default");
        ExperimentRequire(requester != null && requester.DecisionPeriod == 1, "Decision Period must be 1");
        ExperimentRequire(MaxStep == 0 && useRewardV2 && !useOnnxPolicy && !randomActions, "Max Step 0, Reward V2 ON, ONNX/Random OFF required");
        ExperimentRequire(Mathf.Abs(Time.fixedDeltaTime - .02f) < .00001f, "Fixed Timestep must be .02");
        ExperimentRequire(cfg.tilt >= 0 && cfg.tilt <= 20 && cfg.height >= 0 && cfg.height <= .8f + .00001f && cfg.head_percent >= 10 && cfg.head_percent <= 30 && cfg.standing_time > 0 && cfg.standing_time <= 5 && cfg.max_episode_time == 8, "invalid experiment parameters");
        Rigidbody head = headSensor.GetComponentInParent<Rigidbody>();
        ConfigureDemo(cfg.height, cfg.head_percent, true, cfg.tilt, cfg.seed, false, head);
        targetStandingTime = cfg.standing_time;
        maxEpisodeTime = cfg.max_episode_time;
        logEpisodes = false;
        var report = new ExperimentReport
        {
            applied = new ExperimentConfig { protocol = cfg.protocol, seed = cfg.seed, tilt = cfg.tilt, height = dropHeight, head_percent = head.mass * 10f, standing_time = targetStandingTime, max_episode_time = maxEpisodeTime },
            scene = UnityEngine.SceneManagement.SceneManager.GetActiveScene().name,
            fixed_dt = Time.fixedDeltaTime,
            head_mass = head.mass,
            torso_mass = torso.mass,
            decision_period = requester.DecisionPeriod,
            max_step = MaxStep,
            default_solver_iterations = Physics.defaultSolverIterations,
            reward_v2 = useRewardV2,
            spring = new float[6],
            damper = new float[6],
            min_limit = new float[6],
            max_limit = new float[6],
            stability = new float[] { maxStableTilt, minStandingHeight, maxStableSpeed, maxStableAngularSpeed },
            reward_parameters = new float[] { uprightSigma, linearSigma, angularSigma, balanceSigma, safeMargin }
        };
        var bodies = characterReset.GetComponentsInChildren<Rigidbody>();
        report.solver_iterations = new int[bodies.Length];
        for (int i = 0; i < bodies.Length; i++)
        {
            report.total_mass += bodies[i].mass;
            report.solver_iterations[i] = bodies[i].solverIterations;
        }
        for (int i = 0; i < 6; i++)
        {
            ExperimentRequire(!controller.GetJoint(i).UsesNonlinearMapping, "nonlinear mapping must be OFF");
            var joint = controller.GetJoint(i).GetComponent<HingeJoint>();
            ExperimentRequire(joint.useSpring && !joint.useMotor && joint.useLimits, "joint spring/limits required");
            report.spring[i] = joint.spring.spring;
            report.damper[i] = joint.spring.damper;
            report.min_limit[i] = joint.limits.min;
            report.max_limit[i] = joint.limits.max;
        }
        experimentReportPath = System.IO.Path.Combine(System.IO.Path.GetDirectoryName(path), "applied.json");
        pendingExperimentReport = report;
        experimentConfigured = true;
    }

    private void WriteExperimentReportAfterReset()
    {
        if (pendingExperimentReport == null) return;
        float lowest = float.PositiveInfinity;
        foreach (Collider col in characterReset.GetComponentsInChildren<Collider>())
            if (col.enabled && !col.isTrigger && col.attachedRigidbody != null)
                lowest = Mathf.Min(lowest, col.bounds.min.y);
        float actualHeight = lowest - characterReset.GroundY;
        ExperimentRequire(!float.IsInfinity(actualHeight) && !float.IsNaN(actualHeight) && Mathf.Abs(actualHeight - dropHeight) <= .002f, "reset height mismatch");
        pendingExperimentReport.first_reset_height = actualHeight;
        pendingExperimentReport.first_reset_tilt = characterReset.LastInitialTilt;
        System.IO.File.WriteAllText(experimentReportPath, JsonUtility.ToJson(pendingExperimentReport, true));
        Debug.Log("Experiment configured: " + experimentReportPath);
        pendingExperimentReport = null;
    }

    // Called when a new episode starts.
    public override void OnEpisodeBegin()
    {
        demoUI = GetComponent<LandingDemoUI>();
        ConfigureExperimentOnce();
        if (demoUI != null && demoUI.isActiveAndEnabled)
            demoUI.BeforeEpisode(this);

        characterReset.ResetCharacter(dropHeight);
        WriteExperimentReportAfterReset();

        headSensor.ResetSensor();
        torsoSensor.ResetSensor();
        leftFootSensor.ResetSensor();
        rightFootSensor.ResetSensor();

        initialX = torso.position.x;

        standingTime = 0f;
        demoMaxStanding = 0f;
        elapsedTime = 0f;
        currentTilt = 0f;
        isStable = false;
        hasAction = false;

        System.Array.Clear(
            actionBuffer, 0, actionBuffer.Length
        );

        controller.SetStandingPose();
    }

    // Send 29 observations to the agent.
    public override void CollectObservations(
        VectorSensor sensor)
    {
        Vector3 velocity = TorsoVelocity;
        Vector3 up = torso.rotation * Vector3.up;

        float height =
            torso.position.y - characterReset.GroundY;

        // Torso state: 7
        sensor.AddObservation(height / 2f);

        sensor.AddObservation(
            (torso.position.x - initialX) / 3f
        );

        sensor.AddObservation(up.x);
        sensor.AddObservation(up.y);

        sensor.AddObservation(velocity.x / 5f);
        sensor.AddObservation(velocity.y / 5f);

        sensor.AddObservation(
            torso.angularVelocity.z / 10f
        );

        // Joint state: 18
        //for (int i = 0; i < 6; i++)
        //{
        //    JointController joint =
        //        controller.GetJoint(i);

        //    sensor.AddObservation(
        //        joint.CurrentAngle / 180f
        //    );

        //    sensor.AddObservation(
        //        joint.CurrentVelocity / 360f
        //    );

        //    sensor.AddObservation(
        //        joint.TargetAngle / 180f
        //    );
        //}


        // Joint state: 18
        for (int i = 0; i < 6; i++)
        {
            JointController joint = controller.GetJoint(i);

            float angle = joint.CurrentAngle;
            float _velocity = joint.CurrentVelocity;

            if (float.IsNaN(angle) ||
                float.IsInfinity(angle) ||
                float.IsNaN(_velocity) ||
                float.IsInfinity(_velocity))
            {
                throw new System.InvalidOperationException(
                    $"Invalid Joint: {joint.name}, " +
                    $"Angle: {angle}, Velocity: {_velocity}"
                );
            }

            sensor.AddObservation(angle / 180f);
            sensor.AddObservation(_velocity / 360f);
            sensor.AddObservation(joint.TargetAngle / 180f);
        }


        // Ground contact: 2
        sensor.AddObservation(
            leftFootSensor.IsGrounded ? 1f : 0f
        );

        sensor.AddObservation(
            rightFootSensor.IsGrounded ? 1f : 0f
        );

        // Episode state: 2
        sensor.AddObservation(
            standingTime / targetStandingTime
        );

        sensor.AddObservation(
            elapsedTime / maxEpisodeTime
        );
    }

    // Receive six continuous actions.
    public override void OnActionReceived(
        ActionBuffers actions)
    {
        if (demoUI != null && demoUI.isActiveAndEnabled && demoUI.IsFinished) return;

        for (int i = 0; i < 6; i++)
        {
            actionBuffer[i] = Mathf.Clamp(
                actions.ContinuousActions[i],
                -1f,
                1f
            );
        }

        controller.SetActions(actionBuffer);

        hasAction = true;
    }

    private void FixedUpdate()
    {
        // Keep the final pose and prevent scoring after the demo limit.
        if (demoUI != null && demoUI.isActiveAndEnabled && demoUI.IsFinished) return;
        // Wait until the first action arrives.
        if (!hasAction)
            return;

        float dt = Time.fixedDeltaTime;

        elapsedTime += dt;

        EvaluateState();

        if (HasFailed())
        {
            FinishEpisode(false, -1f, "Fall");
            return;
        }

        CalculateReward(dt);

        if (isStable)
            standingTime += dt;
        else
            standingTime = 0f;

        demoMaxStanding = Mathf.Max(demoMaxStanding, standingTime);

        if (standingTime >= targetStandingTime)
        {
            FinishEpisode(true, 1f, "Success");
            return;
        }

        if (elapsedTime >= maxEpisodeTime)
        {
            FinishEpisode(false, -0.5f, "Timeout");
        }
    }

    private void EvaluateState()
    {
        Vector3 up = torso.rotation * Vector3.up;

        currentTilt = Vector3.Angle(
            up, Vector3.up
        );

        float height =
            torso.position.y - characterReset.GroundY;

        bool bothFeetGrounded =
            leftFootSensor.IsGrounded &&
            rightFootSensor.IsGrounded;

        Vector3 velocity = TorsoVelocity;

        float speed = new Vector2(
            velocity.x, velocity.y
        ).magnitude;

        isStable =
            bothFeetGrounded &&
            currentTilt <= maxStableTilt &&
            height >= minStandingHeight &&
            speed <= maxStableSpeed &&
            Mathf.Abs(torso.angularVelocity.z)
                <= maxStableAngularSpeed;
    }

    private bool HasFailed()
    {
        bool bodyContact =
            headSensor.IsGrounded ||
            torsoSensor.IsGrounded;

        bool excessiveTilt = currentTilt >= 75f;

        bool outOfBounds =
            Mathf.Abs(torso.position.x - initialX)
                >= 3f;

        return bodyContact ||
               excessiveTilt ||
               outOfBounds;
    }

    private void CalculateReward(float dt)
    {
        if (useRewardV2)
        {
            CalculateRewardV2(dt);
        }
        else
        {
            CalculateRewardV1(dt);
        }
    }

    private void CalculateRewardV1(float dt)
    {
        bool anyFootGrounded =
            leftFootSensor.IsGrounded ||
            rightFootSensor.IsGrounded;

        // No standing reward while airborne.
        if (!anyFootGrounded)
            return;

        float height =
            torso.position.y - characterReset.GroundY;

        Vector3 up = torso.rotation * Vector3.up;
        Vector3 velocity = TorsoVelocity;

        float speed = new Vector2(
            velocity.x, velocity.y
        ).magnitude;

        float uprightReward =
            Mathf.InverseLerp(0.5f, 1f, up.y);

        float heightReward =
            Mathf.InverseLerp(0.5f, 1f, height);

        float velocityReward =
            Mathf.Exp(-speed * speed);

        float reward =
            0.4f * uprightReward +
            0.35f * heightReward +
            0.25f * velocityReward;

        AddReward(0.15f * reward * dt);
    }

    private float GaussianReward(float value, float sigma)
    {
        sigma = Mathf.Max(0.0001f, sigma);

        float normalized = value / sigma;

        return Mathf.Exp(
            -normalized * normalized
        );
    }


    private float BalanceReward(float margin)
    {
        float error = Mathf.Max(
            0f,
            safeMargin - margin
        );

        return GaussianReward(
            error,
            balanceSigma
        );
    }


    private void CalculateRewardV2(float dt)
    {
        // Validate CoM Tracker reference.
        if (comTracker == null ||
            !comTracker.isActiveAndEnabled)
        {
            throw new System.InvalidOperationException(
                "Reward V2 requires an active " +
                "CenterOfMassTracker."
            );
        }

        // No standing reward while airborne.
        if (!comTracker.HasSupport)
        {
            return;
        }

        // ==========================
        // 1. Upright Reward
        // ==========================

        float uprightReward = GaussianReward(
            currentTilt,
            uprightSigma
        );

        // ==========================
        // 2. CoM Balance Reward
        // ==========================

        float comReward = BalanceReward(
            comTracker.StabilityMargin
        );

        // ==========================
        // 3. Capture Point Reward
        // ==========================

        float cpReward = BalanceReward(
            comTracker.CaptureMargin
        );

        // ==========================
        // 4. Linear Velocity Reward
        // ==========================

        Vector3 velocity = TorsoVelocity;

        float speed = new Vector2(
            velocity.x,
            velocity.y
        ).magnitude;

        float linearReward = GaussianReward(
            speed,
            linearSigma
        );

        // ==========================
        // 5. Angular Velocity Reward
        // ==========================

        float angularSpeed = Mathf.Abs(
            torso.angularVelocity.z
        );

        float angularReward = GaussianReward(
            angularSpeed,
            angularSigma
        );

        // ==========================
        // 6. Standing Height Reward
        // ==========================

        float heightReward = Mathf.InverseLerp(
            0.5f,
            minStandingHeight,
            torso.position.y
        );

        // ==========================
        // 7. Stable Standing Reward
        // ==========================

        float stableReward = isStable
            ? 1f
            : 0f;

        // ==========================
        // Weighted Reward
        // ==========================

        float reward =
            0.20f * uprightReward +
            0.10f * comReward +
            0.20f * cpReward +
            0.10f * linearReward +
            0.15f * angularReward +
            0.10f * heightReward +
            0.15f * stableReward;

        // Numerical stability check.
        if (float.IsNaN(reward) ||
            float.IsInfinity(reward))
        {
            throw new System.InvalidOperationException(
                "Invalid Reward V2 value."
            );
        }

        // Preserve the original reward scale.
        AddReward(0.15f * reward * dt);
    }


    private void FinishEpisode(
        bool success,
        float terminalReward,
        string reason)
    {
        AddReward(terminalReward);

        if (success)
            successCount++;
        else
            failureCount++;

        if (logEpisodes)
        {
            Debug.Log(
                $"Episode: {reason} | " +
                $"Reward: {GetCumulativeReward():F3} | " +
                $"Standing: {standingTime:F2}s | " +
                $"Elapsed: {elapsedTime:F2}s | " +
                $"Success: {successCount} | " +
                $"Failure: {failureCount}"
            );
        }

        if (demoUI != null && demoUI.isActiveAndEnabled)
            demoUI.RecordEpisode(success, reason, characterReset.LastInitialTilt,
                GetCumulativeReward(), demoMaxStanding, elapsedTime);

        hasAction = false;

        // The demo has already paused at its requested episode limit.
        // Defer resetting until Apply & restart invokes EpisodeInterrupted().
        if (demoUI != null && demoUI.isActiveAndEnabled && demoUI.IsFinished) return;

        EndEpisode();
    }

    // Test without Python or a trained model.
    public override void Heuristic(
        in ActionBuffers actionsOut)
    {
        var actions = actionsOut.ContinuousActions;

        if (useOnnxPolicy)
        {
            if (landingInference == null)
                throw new System.InvalidOperationException(
                    "Assign LandingInference before enabling ONNX policy.");

            // Reuse the exact observations collected by ML-Agents for this decision.
            landingInference.Predict(GetObservations(), actions);
            return;
        }

        for (int i = 0; i < actions.Length; i++)
        {
            actions[i] = randomActions
                ? Random.Range(-1f, 1f)
                : 0f;
        }
    }
}
