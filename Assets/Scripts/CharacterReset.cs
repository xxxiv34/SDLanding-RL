using UnityEngine;

[DefaultExecutionOrder(-100)]
public class CharacterReset : MonoBehaviour
{
    [Header("References")]
    [SerializeField]
    private SDCharacterController characterController;

    [SerializeField] private Collider leftFootCollider;
    [SerializeField] private Collider rightFootCollider;

    [Header("Spawn Settings")]
    [SerializeField] private float groundY = 0f;

    public enum TiltDistribution
    {
        Uniform = 0,
        HardAngleFocused = 1
    }

    [Header("Initial Tilt Randomization")]
    [SerializeField]
    private bool randomizeInitialTilt = false;

    [SerializeField, Range(0f, 45f)]
    private float maxInitialTilt = 5f;

    [SerializeField, Range(-45f, 45f)]
    private float fixedInitialTilt = 0f;

    [SerializeField]
    private TiltDistribution initialTiltDistribution = TiltDistribution.Uniform;

    [Tooltip("Boundary between ordinary and hard tilt angles (degrees).")]
    [SerializeField, Range(0f, 45f)]
    private float hardAngleThreshold = 10f;

    [SerializeField]
    private int tiltSeed = 123;

    [SerializeField]
    private bool logInitialTilt = false;

    [Header("Initial Tilt Runtime Data")]
    [SerializeField]
    private float lastInitialTilt;

    private System.Random tiltRandom;

    public float LastInitialTilt => lastInitialTilt;

    [Min(0f)]
    [SerializeField] private float dropHeight = 0.3f;

    [Header("Debug Settings")]
    [SerializeField] private bool resetRequested = false;
    [SerializeField] private bool autoReset = false;

    [Min(0.1f)]
    [SerializeField] private float resetInterval = 5f;

    private Rigidbody[] bodies;
    private Vector3[] initialPositions;
    private Quaternion[] initialRotations;

    public float GroundY => groundY;

    private float initialFootBottom;
    private float elapsedTime;

    private bool initialized;

    public int ResetCount { get; private set; }

    // Demo only: restart RNG once per new run, not every episode.
    public void ConfigureDemoTilt(bool randomTilt, float angle, int seed)
    {
        randomizeInitialTilt = randomTilt;
        if (randomTilt) maxInitialTilt = Mathf.Clamp(angle, 0f, 20f);
        else fixedInitialTilt = Mathf.Clamp(angle, -20f, 20f);
        initialTiltDistribution = TiltDistribution.Uniform;
        tiltSeed = seed;
        tiltRandom = new System.Random(seed);
        autoReset = false;
        resetRequested = false;
    }

    private void Start()
    {
        if (!initialized)
        {
            ResetCharacter(dropHeight);
        }
    }

    public void InitializeIfNeeded()
    {
        if (initialized)
            return;

        if (characterController == null ||
            !characterController.IsReady ||
            leftFootCollider == null ||
            rightFootCollider == null)
        {
            throw new System.InvalidOperationException(
                "CharacterReset references are not ready."
            );
        }

        SaveInitialPose();
    }

    private void SaveInitialPose()
    {
        bodies = GetComponentsInChildren<Rigidbody>();

        initialPositions = new Vector3[bodies.Length];
        initialRotations = new Quaternion[bodies.Length];

        for (int i = 0; i < bodies.Length; i++)
        {
            initialPositions[i] = bodies[i].position;
            initialRotations[i] = bodies[i].rotation;
        }

        Physics.SyncTransforms();

        initialFootBottom = Mathf.Min(
            leftFootCollider.bounds.min.y,
            rightFootCollider.bounds.min.y
        );

        initialized = true;
    }

    public void ResetCharacter(float height)
    {
        InitializeIfNeeded();

        height = Mathf.Max(0f, height);

        float offsetY =
            groundY + height - initialFootBottom;

        Vector3 offset = Vector3.up * offsetY;

        // Reset the previous control targets.
        characterController.SetStandingPose();

        // Restore every Rigidbody.
        for (int i = 0; i < bodies.Length; i++)
        {
            Rigidbody rb = bodies[i];

            rb.position = initialPositions[i] + offset;
            rb.rotation = initialRotations[i];

#if UNITY_6000_0_OR_NEWER
            rb.linearVelocity = Vector3.zero;
#else
            rb.velocity = Vector3.zero;
#endif

            rb.angularVelocity = Vector3.zero;

            rb.WakeUp();
        }

        Physics.SyncTransforms();
        ApplyInitialTilt(height);

        elapsedTime = 0f;
        ResetCount++;

        //Debug.Log(
        //    $"Reset #{ResetCount} | Drop height: {height:F2} m"
        //);
    }

    private float SampleInitialTilt()
    {
        if (!randomizeInitialTilt)
        {
            return fixedInitialTilt;
        }

        if (tiltRandom == null)
        {
            tiltRandom = new System.Random(tiltSeed);
        }

        float sample = (float)tiltRandom.NextDouble();

        // One random draw per reset, as in the original uniform mode.
        // Invalid/degenerate hard-angle ranges fall back to uniform sampling.
        if (initialTiltDistribution == TiltDistribution.HardAngleFocused &&
            hardAngleThreshold > 0f && hardAngleThreshold < maxInitialTilt)
        {
            // 50%: hard backward tilt.
            if (sample < 0.5f)
            {
                return Mathf.Lerp(-maxInitialTilt, -hardAngleThreshold,
                    sample / 0.5f);
            }

            // 30%: ordinary tilt (retain previously learned skills).
            if (sample < 0.8f)
            {
                return Mathf.Lerp(-hardAngleThreshold, hardAngleThreshold,
                    (sample - 0.5f) / 0.3f);
            }

            // 20%: hard forward tilt.
            return Mathf.Lerp(hardAngleThreshold, maxInitialTilt,
                (sample - 0.8f) / 0.2f);
        }

        // Original uniform mode: keep the exact same random sequence and mapping.
        return Mathf.Lerp(
            -maxInitialTilt,
            maxInitialTilt,
            sample
        );
    }


    private void ApplyInitialTilt(float height)
    {
        lastInitialTilt = SampleInitialTilt();

        // Preserve the original reset when tilt is zero.
        if (Mathf.Abs(lastInitialTilt) < 0.00001f)
        {
            if (logInitialTilt)
            {
                Debug.Log(
                    $"Initial Tilt: 0.00 deg | " +
                    $"Drop Height: {height:F3} m"
                );
            }

            return;
        }

        Rigidbody[] tiltBodies =
            GetComponentsInChildren<Rigidbody>();

        Collider[] tiltColliders =
            GetComponentsInChildren<Collider>();

        Physics.SyncTransforms();

        // ==========================
        // 1. Calculate whole-body CoM
        // ==========================

        Vector3 pivot = Vector3.zero;
        float massSum = 0f;

        foreach (Rigidbody rb in tiltBodies)
        {
            pivot += rb.worldCenterOfMass * rb.mass;
            massSum += rb.mass;
        }

        if (massSum <= 0f)
        {
            throw new System.InvalidOperationException(
                "Initial Tilt: No valid rigidbodies."
            );
        }

        pivot /= massSum;

        // ==========================
        // 2. Rotate the entire body
        // ==========================

        // Forward tilt is positive in our observations.
        // Unity's negative Z rotation tilts toward +X.

        Quaternion tiltRotation =
            Quaternion.AngleAxis(
                -lastInitialTilt,
                Vector3.forward
            );

        foreach (Rigidbody rb in tiltBodies)
        {
            Vector3 newPosition =
                pivot +
                tiltRotation * (rb.position - pivot);

            Quaternion newRotation =
                tiltRotation * rb.rotation;

            rb.position = newPosition;
            rb.rotation = newRotation;

            rb.transform.SetPositionAndRotation(
                newPosition,
                newRotation
            );
        }

        Physics.SyncTransforms();

        // ==========================
        // 3. Restore the drop height
        // ==========================

        float lowestY = float.PositiveInfinity;

        foreach (Collider col in tiltColliders)
        {
            if (!col.enabled ||
                col.isTrigger ||
                col.attachedRigidbody == null)
            {
                continue;
            }

            lowestY = Mathf.Min(
                lowestY,
                col.bounds.min.y
            );
        }

        if (float.IsInfinity(lowestY))
        {
            throw new System.InvalidOperationException(
                "Initial Tilt: No valid colliders."
            );
        }

        float desiredBottomY =
            groundY + Mathf.Max(0f, height);

        float heightCorrection =
            desiredBottomY - lowestY;

        Vector3 correction =
            Vector3.up * heightCorrection;

        // ==========================
        // 4. Apply vertical correction
        // ==========================

        foreach (Rigidbody rb in tiltBodies)
        {
            Vector3 newPosition =
                rb.position + correction;

            rb.position = newPosition;
            rb.transform.position = newPosition;

#if UNITY_6000_0_OR_NEWER
        rb.linearVelocity = Vector3.zero;
#else
            rb.velocity = Vector3.zero;
#endif

            rb.angularVelocity = Vector3.zero;

            rb.WakeUp();
        }

        Physics.SyncTransforms();

        // ==========================
        // 5. Validate and log
        // ==========================

        if (logInitialTilt)
        {
            float actualBottomY =
                float.PositiveInfinity;

            foreach (Collider col in tiltColliders)
            {
                if (!col.enabled ||
                    col.isTrigger ||
                    col.attachedRigidbody == null)
                {
                    continue;
                }

                actualBottomY = Mathf.Min(
                    actualBottomY,
                    col.bounds.min.y
                );
            }

            float actualDropHeight =
                actualBottomY - groundY;

            Debug.Log(
                $"Initial Tilt: {lastInitialTilt:+0.00;-0.00;0.00} deg | " +
                $"Requested Height: {height:F3} m | " +
                $"Actual Height: {actualDropHeight:F3} m | " +
                $"Seed: {tiltSeed}"
            );
        }
    }


    private void FixedUpdate()
    {
        elapsedTime += Time.fixedDeltaTime;

        if (resetRequested ||
            (autoReset && elapsedTime >= resetInterval))
        {
            resetRequested = false;
            ResetCharacter(dropHeight);
        }
    }

    [ContextMenu("Reset Character")]
    private void RequestReset()
    {
        if (Application.isPlaying)
            resetRequested = true;
    }
}
