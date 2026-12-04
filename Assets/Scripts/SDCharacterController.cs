using UnityEngine;

[DefaultExecutionOrder(-200)]
public class SDCharacterController : MonoBehaviour
{
    public const int ActionSize = 6;

    [Header("Left Leg")]
    [SerializeField] private JointController hipL;
    [SerializeField] private JointController kneeL;
    [SerializeField] private JointController ankleL;

    [Header("Right Leg")]
    [SerializeField] private JointController hipR;
    [SerializeField] private JointController kneeR;
    [SerializeField] private JointController ankleR;

    private JointController[] joints;

    public bool IsReady { get; private set; }

    private void Awake()
    {
        joints = new JointController[]
        {
            hipL, kneeL, ankleL,
            hipR, kneeR, ankleR
        };

        foreach (JointController joint in joints)
        {
            if (joint == null)
            {
                Debug.LogError("Joint reference is missing!", this);
                return;
            }
        }

        IsReady = true;
    }

    // Apply six normalized RL actions.
    public void SetActions(float[] actions)
    {
        if (!IsReady)
            return;

        if (actions == null || actions.Length != ActionSize)
        {
            Debug.LogError("Exactly 6 actions are required.");
            return;
        }

        for (int i = 0; i < ActionSize; i++)
        {
            joints[i].SetAction(actions[i]);
        }
    }

    // Set all joint targets to zero degrees.
    public void SetStandingPose()
    {
        if (!IsReady)
            return;

        foreach (JointController joint in joints)
        {
            joint.SetTargetAngle(0f);
        }
    }

    public float[] GetJointAngles()
    {
        float[] angles = new float[ActionSize];

        for (int i = 0; i < ActionSize; i++)
        {
            angles[i] = joints[i].CurrentAngle;
        }

        return angles;
    }

    public JointController GetJoint(int index)
    {
        return joints[index];
    }

    [ContextMenu("Test Standing Pose")]
    private void TestStandingPose()
    {
        if (!Application.isPlaying)
            return;

        SetStandingPose();
    }

    [ContextMenu("Test Squat Pose")]
    private void TestSquatPose()
    {
        if (!Application.isPlaying || !IsReady)
            return;

        hipL.SetTargetAngle(20f);
        kneeL.SetTargetAngle(-40f);
        ankleL.SetTargetAngle(20f);

        hipR.SetTargetAngle(20f);
        kneeR.SetTargetAngle(-40f);
        ankleR.SetTargetAngle(20f);
    }
}
