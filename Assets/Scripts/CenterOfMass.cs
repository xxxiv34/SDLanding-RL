using UnityEngine;

[DefaultExecutionOrder(-75)]
public class CenterOfMassTracker : MonoBehaviour
{
    [Header("Foot Colliders")]
    [SerializeField] private Collider footL;
    [SerializeField] private Collider footR;

    [Header("Contact Sensors")]
    [SerializeField] private ContactSensor footSensorL;
    [SerializeField] private ContactSensor footSensorR;

    [Header("Environment")]
    [SerializeField] private float groundY = 0f;

    [Header("Visualization")]
    [SerializeField] private bool showGizmos = true;
    [SerializeField] private bool showBodyCoMs = true;
    [SerializeField] private float sphereRadius = 0.04f;

    [Header("Debug Logging")]
    [SerializeField] private bool logDebug = false;
    [SerializeField] private float logInterval = 0.1f;

    [Header("Runtime Data")]
    [SerializeField] private int bodyCount;
    [SerializeField] private float totalMass;
    [SerializeField] private Vector3 centerOfMass;
    [SerializeField] private Vector3 comVelocity;

    [SerializeField] private bool hasSupport;
    [SerializeField] private float supportMinX;
    [SerializeField] private float supportMaxX;
    [SerializeField] private float supportCenterX;
    [SerializeField] private float stabilityMargin;
    [SerializeField] private bool isCoMInsideSupport;

    [Header("Capture Point")]
    [SerializeField] private float capturePointX;
    [SerializeField] private float captureMargin;
    [SerializeField] private bool isCapturePointInside;
    [SerializeField] private bool showCapturePoint = true;

    public float CapturePointX => capturePointX;
    public float CaptureMargin => captureMargin;

    public bool IsCapturePointInside =>
        isCapturePointInside;

    private Rigidbody[] bodies;
    private float logTimer;

    // Public properties for future RL observations
    // and reward calculations.

    public float TotalMass => totalMass;
    public Vector3 CenterOfMass => centerOfMass;
    public Vector3 CoMVelocity => comVelocity;

    public bool HasSupport => hasSupport;
    public float SupportMinX => supportMinX;
    public float SupportMaxX => supportMaxX;
    public float SupportCenterX => supportCenterX;
    public float StabilityMargin => stabilityMargin;

    public bool IsCoMInsideSupport =>
        isCoMInsideSupport;


    private void Awake()
    {
        bodies = GetComponentsInChildren<Rigidbody>();

        bodyCount = bodies.Length;

        if (bodyCount == 0 ||
            footL == null ||
            footR == null ||
            footSensorL == null ||
            footSensorR == null)
        {
            Debug.LogError(
                "CenterOfMassTracker: Missing references.",
                this
            );

            enabled = false;
            return;
        }

        Debug.Log(
            $"CoM Tracker initialized: {bodyCount} bodies"
        );
    }


    private void FixedUpdate()
    {
        CalculateCenterOfMass();
        CalculateSupportRegion();
        CalculateCapturePoint();

        if (logDebug)
        {
            logTimer += Time.fixedDeltaTime;

            if (logTimer >= Mathf.Max(0.02f, logInterval))
            {
                logTimer = 0f;
                PrintDebugInfo();
            }
        }
    }


    // ==============================
    // Whole-body Center of Mass
    // ==============================

    private void CalculateCenterOfMass()
    {
        totalMass = 0f;

        Vector3 weightedPosition = Vector3.zero;
        Vector3 weightedVelocity = Vector3.zero;

        foreach (Rigidbody rb in bodies)
        {
            float mass = rb.mass;

            totalMass += mass;

            weightedPosition +=
                rb.worldCenterOfMass * mass;

#if UNITY_6000_0_OR_NEWER
            weightedVelocity +=
                rb.linearVelocity * mass;
#else
            weightedVelocity +=
                rb.velocity * mass;
#endif
        }

        if (totalMass > 0f)
        {
            centerOfMass =
                weightedPosition / totalMass;

            comVelocity =
                weightedVelocity / totalMass;
        }
    }


    // ==============================
    // Support Region (2.5D)
    // ==============================

    private void CalculateSupportRegion()
    {
        bool leftGrounded = footSensorL.IsGrounded;
        bool rightGrounded = footSensorR.IsGrounded;

        hasSupport = leftGrounded || rightGrounded;

        if (!hasSupport)
        {
            supportMinX = 0f;
            supportMaxX = 0f;
            supportCenterX = 0f;
            stabilityMargin = 0f;
            isCoMInsideSupport = false;

            return;
        }

        supportMinX = float.PositiveInfinity;
        supportMaxX = float.NegativeInfinity;

        if (leftGrounded)
        {
            IncludeFootBounds(footL);
        }

        if (rightGrounded)
        {
            IncludeFootBounds(footR);
        }

        supportCenterX =
            (supportMinX + supportMaxX) * 0.5f;

        float distanceToMin =
            centerOfMass.x - supportMinX;

        float distanceToMax =
            supportMaxX - centerOfMass.x;

        stabilityMargin = Mathf.Min(
            distanceToMin,
            distanceToMax
        );

        isCoMInsideSupport =
            stabilityMargin >= 0f;
    }


    private void IncludeFootBounds(Collider foot)
    {
        Bounds bounds = foot.bounds;

        supportMinX = Mathf.Min(
            supportMinX,
            bounds.min.x
        );

        supportMaxX = Mathf.Max(
            supportMaxX,
            bounds.max.x
        );
    }


    // ==============================
    // Debug Logging
    // ==============================

    private void PrintDebugInfo()
    {
        string supportText = hasSupport
            ? $"[{supportMinX:F3}, {supportMaxX:F3}]"
            : "AIRBORNE";

        string marginText = hasSupport
            ? stabilityMargin.ToString("F3")
            : "N/A";

        string cpText = hasSupport
            ? capturePointX.ToString("F3")
            : "N/A";

        string cpMarginText = hasSupport
            ? captureMargin.ToString("F3")
            : "N/A";

        Debug.Log(
            $"Time: {Time.fixedTime:F2} | " +
            $"Mass: {totalMass:F2}kg | " +
            $"CoM X/Y: {centerOfMass.x:F3}/" +
            $"{centerOfMass.y:F3} | " +
            $"CoM Vx/Vy: {comVelocity.x:F3}/" +
            $"{comVelocity.y:F3} | " +
            $"Support: {supportText} | " +
            $"CoM Margin: {marginText} | " +
            $"CP X: {cpText} | " +
            $"CP Margin: {cpMarginText}"
        );
    }


    // ==============================
    // Scene Visualization
    // ==============================

    private void OnDrawGizmos()
    {
        if (!Application.isPlaying ||
            !showGizmos ||
            !enabled ||
            bodies == null ||
            totalMass <= 0f)
        {
            return;
        }

        // Individual Rigidbody centers of mass.

        if (showBodyCoMs)
        {
            foreach (Rigidbody rb in bodies)
            {
                Gizmos.color = Color.cyan;

                Gizmos.DrawSphere(
                    rb.worldCenterOfMass,
                    sphereRadius * 0.4f
                );
            }
        }

        // Whole-body CoM.

        Gizmos.color = Color.red;

        Gizmos.DrawSphere(
            centerOfMass,
            sphereRadius
        );

        Vector3 projection = new Vector3(
            centerOfMass.x,
            groundY + 0.005f,
            centerOfMass.z
        );

        // Vertical CoM projection.

        Gizmos.color = Color.yellow;

        Gizmos.DrawLine(
            centerOfMass,
            projection
        );

        Gizmos.DrawSphere(
            projection,
            sphereRadius * 0.5f
        );

        // No support region while airborne.

        if (!hasSupport)
        {
            return;
        }

        // Estimated support region.

        Vector3 supportStart = new Vector3(
            supportMinX,
            groundY + 0.01f,
            centerOfMass.z
        );

        Vector3 supportEnd = new Vector3(
            supportMaxX,
            groundY + 0.01f,
            centerOfMass.z
        );

        Gizmos.color = Color.green;

        Gizmos.DrawLine(
            supportStart,
            supportEnd
        );

        Gizmos.DrawSphere(
            supportStart,
            sphereRadius * 0.4f
        );

        Gizmos.DrawSphere(
            supportEnd,
            sphereRadius * 0.4f
        );

        // Support center.

        Vector3 supportCenter = new Vector3(
            supportCenterX,
            groundY + 0.01f,
            centerOfMass.z
        );

        Gizmos.color = Color.white;

        Gizmos.DrawSphere(
            supportCenter,
            sphereRadius * 0.4f
        );

        // Distance between CoM and support center.

        Gizmos.color = isCoMInsideSupport
            ? Color.green
            : Color.red;

        Gizmos.DrawLine(
            projection,
            supportCenter
        );

        // Capture Point visualization
        if (showCapturePoint && hasSupport)
        {
            Vector3 cpPosition = new Vector3(
                capturePointX,
                groundY + 0.025f,
                centerOfMass.z
            );

            Gizmos.color = Color.magenta;

            Gizmos.DrawSphere(
                cpPosition,
                sphereRadius * 0.6f
            );

            Gizmos.DrawLine(
                projection,
                cpPosition
            );
        }
    }

    private void CalculateCapturePoint()
    {
        if (!hasSupport)
        {
            capturePointX = centerOfMass.x;
            captureMargin = 0f;
            isCapturePointInside = false;

            return;
        }

        float height = Mathf.Max(
            0.05f,
            centerOfMass.y - groundY
        );

        float gravity = Mathf.Max(
            0.001f,
            Mathf.Abs(Physics.gravity.y)
        );

        float omega = Mathf.Sqrt(
            gravity / height
        );

        capturePointX =
            centerOfMass.x +
            comVelocity.x / omega;

        captureMargin = Mathf.Min(
            capturePointX - supportMinX,
            supportMaxX - capturePointX
        );

        isCapturePointInside =
            captureMargin >= 0f;
    }
}

