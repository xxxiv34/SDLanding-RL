
using UnityEngine;

[DefaultExecutionOrder(-300)]
[RequireComponent(typeof(HingeJoint))]
public class JointController : MonoBehaviour
{
    [Header("PD Parameters")]
    [SerializeField] private float kp = 15f;
    [SerializeField] private float kd = 2f;

    [Header("Target Angle (Degrees)")]
    [SerializeField] private float targetAngle = 0f;

    private HingeJoint joint;
    private Rigidbody body;
    private Rigidbody connectedBody;

    private Quaternion initialRelativeRotation;

    [Header("Action Mapping")]
    [SerializeField]
    private bool useNonlinearMapping = false;

    [Header("Debug")]
    [SerializeField] private float measuredAngle;
    [SerializeField] private float measuredVelocity;

    public float CurrentAngle => CalculateAngle();
    public float CurrentVelocity => CalculateVelocity();
    public float TargetAngle => targetAngle;
    public bool UsesNonlinearMapping => useNonlinearMapping;

    private void Awake()
    {
        joint = GetComponent<HingeJoint>();
        body = GetComponent<Rigidbody>();
        connectedBody = joint.connectedBody;

        // Store the initial relative rotation.
        initialRelativeRotation =
            Quaternion.Inverse(connectedBody.rotation)
            * body.rotation;

        joint.useMotor = false;
        joint.useSpring = true;

        ApplySpring();
    }

    private void FixedUpdate()
    {
        measuredAngle = CalculateAngle();
        measuredVelocity = CalculateVelocity();

        ApplySpring();
    }

    private float CalculateAngle()
    {
        Quaternion relativeRotation =
            Quaternion.Inverse(connectedBody.rotation)
            * body.rotation;

        Quaternion deltaRotation =
            Quaternion.Inverse(initialRelativeRotation)
            * relativeRotation;

        Vector3 axis = joint.axis.normalized;

        Vector3 reference = Vector3.up;

        Vector3 rotated =
            deltaRotation * reference;

        rotated = Vector3.ProjectOnPlane(
            rotated, axis
        );

        if (float.IsNaN(rotated.sqrMagnitude) ||
            float.IsInfinity(rotated.sqrMagnitude) ||
            rotated.sqrMagnitude < 0.000001f)
        {
            return float.NaN;
        }

        return Vector3.SignedAngle(
            reference,
            rotated,
            axis
        );
    }

    private float CalculateVelocity()
    {
        Vector3 relativeVelocity =
            body.angularVelocity -
            connectedBody.angularVelocity;

        Vector3 worldAxis =
            body.rotation * joint.axis.normalized;

        return Vector3.Dot(
            relativeVelocity,
            worldAxis
        ) * Mathf.Rad2Deg;
    }

    private void ApplySpring()
    {
        JointSpring spring = joint.spring;

        spring.spring = kp;
        spring.damper = kd;

        if (joint.useLimits)
        {
            targetAngle = Mathf.Clamp(
                targetAngle,
                joint.limits.min,
                joint.limits.max
            );
        }

        spring.targetPosition = targetAngle;

        joint.spring = spring;
    }

    public void SetTargetAngle(float angle)
    {
        targetAngle = angle;

        if (joint != null)
            ApplySpring();
    }


    public void SetAction(float action)
    {
        action = Mathf.Clamp(action, -1f, 1f);

        float min = joint.limits.min;
        float max = joint.limits.max;

        float angle;

        if (useNonlinearMapping && action < 0f)
        {
            // Match the positive-side sensitivity
            // around the neutral pose.
            float linearScale = max;

            // Preserve the full negative joint limit.
            float cubicScale = -min - max;

            angle =
                linearScale * action +
                cubicScale * action * action * action;
        }
        else
        {
            // Original piecewise-linear mapping.
            angle = action >= 0f
                ? action * max
                : -action * min;
        }

        SetTargetAngle(angle);
    }

}
