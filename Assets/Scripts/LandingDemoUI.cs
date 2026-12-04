using System;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;
using Unity.MLAgents.Policies;

// Standalone demo panel. Attach ONLY in the demo scene, on the Agent object.
[DisallowMultipleComponent]
[RequireComponent(typeof(SDCharacterAgent))]
public sealed class LandingDemoUI : MonoBehaviour
{
    [SerializeField] private Rigidbody head;
    private SDCharacterAgent agent;
    private bool initialized, pending = true, restartRequested, paused, finished;
    private float previousTimeScale = 1f;
    private int heightIndex, massIndex = 1, tiltMode, tilt = 10, fixedTilt;
    private int policyIndex, limitIndex = 1, speedIndex = 1;
    private string seedText = "123", notice = "";
    private int seed = 123, successes, failures, timeouts;
    private float rewardTotal;
    private string lastResult = "--";
    private float lastStanding;
    private readonly float[] heights = { 0.3f, 0.5f, 0.8f };
    private readonly int[] masses = { 10, 20, 30 };
    private readonly int[] limits = { 10, 100, 0 };
    private readonly float[] speeds = { 0.5f, 1f, 2f, 5f };
    private float activeHeight, activeMass, activeTilt;
    private int activeSeed, activeLimit;
    private bool activeRandom, activePpo;
    private readonly StringBuilder csv = new StringBuilder();
    private int Completed => successes + failures;
    public bool IsFinished => finished;
    private static CultureInfo Inv => CultureInfo.InvariantCulture;

    private void Awake()
    {
        agent = GetComponent<SDCharacterAgent>();
        previousTimeScale = Time.timeScale;
    }

    // Called before CharacterReset.ResetCharacter, including on the first episode.
    public void BeforeEpisode(SDCharacterAgent source)
    {
        if (!pending) return;
        var behavior = source.GetComponent<BehaviorParameters>();
        if (behavior == null || behavior.BehaviorType != BehaviorType.HeuristicOnly)
            throw new InvalidOperationException("Demo requires Behavior Type = Heuristic Only.");
        if (!int.TryParse(seedText, NumberStyles.Integer, Inv, out seed))
            throw new InvalidOperationException("Invalid demo seed.");
        source.ConfigureDemo(heights[heightIndex], masses[massIndex], tiltMode == 0,
            tiltMode == 0 ? tilt : fixedTilt, seed, policyIndex == 0, head);
        activeHeight = heights[heightIndex];
        activeMass = masses[massIndex];
        activeRandom = tiltMode == 0;
        activeTilt = activeRandom ? tilt : fixedTilt;
        activeSeed = seed;
        activePpo = policyIndex == 0;
        activeLimit = limits[limitIndex];
        successes = failures = timeouts = 0;
        rewardTotal = lastStanding = 0f;
        lastResult = "--";
        csv.Clear();
        csv.AppendLine("episode,policy,drop_height,head_mass_percent,tilt_mode,tilt_setting,seed,initial_tilt,success,result,reward,max_standing_time,duration");
        initialized = true;
        pending = false;
        finished = paused = false;
        notice = "New run started. Previous statistics cleared.";
    }

    public void RecordEpisode(bool success, string reason, float initialTilt,
                              float reward, float maxStanding, float duration)
    {
        if (!initialized || finished) return;
        if (success) successes++; else failures++;
        if (reason == "Timeout") timeouts++;
        rewardTotal += reward;
        lastResult = reason;
        lastStanding = maxStanding;
        csv.AppendLine(string.Format(Inv,
            "{0},{1},{2:F2},{3:F0},{4},{5:F0},{6},{7:F6},{8},{9},{10:F6},{11:F6},{12:F6}",
            Completed, activePpo ? "PPO" : "Zero", activeHeight, activeMass,
            activeRandom ? "random" : "fixed", activeTilt, activeSeed, initialTilt,
            success ? 1 : 0, reason, reward, maxStanding, duration));
        if (activeLimit > 0 && Completed >= activeLimit)
        {
            finished = true;
            paused = true;
            Time.timeScale = 0f;
            notice = "Evaluation complete. Export CSV or start another run.";
            Debug.Log($"Demo complete | {successes}/{Completed} success | {100f * successes / Completed:F1}%", this);
        }
    }

    private void Update()
    {
        if (restartRequested && initialized)
        {
            restartRequested = false;
            pending = true;
            agent.RestartDemoEpisode();
        }
        // Change simulated time per real second, not physics timestep.
        if (initialized) Time.timeScale = paused || finished ? 0f : speeds[speedIndex];
    }

    private void OnDisable()
    {
        Time.timeScale = previousTimeScale;
    }

    private void SaveCsv()
    {
        if (Completed == 0) { notice = "No completed episodes yet."; return; }
        try
        {
            string path = Path.Combine(Application.persistentDataPath,
                "landing_" + DateTime.Now.ToString("yyyyMMdd_HHmmss_fff", Inv) + ".csv");
            File.WriteAllText(path, csv.ToString(), new UTF8Encoding(false));
            notice = "Saved: " + path;
            Debug.Log(notice, this);
        }
        catch (Exception e) { notice = "CSV error: " + e.Message; }
    }

    // Visual layer only. Keep all simulation and CSV logic above unchanged.
    private GUIStyle label, small, heading, titleStyle, metric, button, selected, input, primary;
    private readonly System.Collections.Generic.List<Texture2D> uiTextures =
        new System.Collections.Generic.List<Texture2D>();
    private static readonly Color Ink = new Color32(222, 234, 243, 255);
    private static readonly Color Muted = new Color32(155, 177, 194, 255);
    private static readonly Color Accent = new Color32(102, 213, 174, 255);
    private static readonly Color Panel = new Color32(23, 36, 48, 255);
    private static readonly Color Card = new Color32(32, 49, 63, 255);

    private Texture2D Solid(Color color)
    {
        var tex = new Texture2D(1, 1, TextureFormat.RGBA32, false);
        tex.hideFlags = HideFlags.HideAndDontSave;
        tex.SetPixel(0, 0, color);
        tex.Apply();
        uiTextures.Add(tex);
        return tex;
    }

    private GUIStyle TextStyle(int size, Color color, bool bold = false)
    {
        var s = new GUIStyle(GUI.skin.label)
        {
            fontSize = size,
            fontStyle = bold ? FontStyle.Bold : FontStyle.Normal,
            alignment = TextAnchor.MiddleLeft,
            padding = new RectOffset(0, 0, 0, 0)
        };
        s.normal.textColor = color;
        return s;
    }

    private GUIStyle ButtonStyle(Color normal, Color hover, Color text)
    {
        var s = new GUIStyle(GUI.skin.button)
        {
            fontSize = 13,
            fontStyle = FontStyle.Bold,
            alignment = TextAnchor.MiddleCenter,
            border = new RectOffset(0, 0, 0, 0),
            padding = new RectOffset(2, 2, 0, 0)
        };
        s.normal.background = Solid(normal); s.hover.background = Solid(hover);
        s.active.background = s.hover.background; s.focused.background = s.normal.background;
        s.normal.textColor = s.hover.textColor = s.active.textColor = s.focused.textColor = text;
        return s;
    }

    private void InitStyles()
    {
        if (label != null) return;
        label = TextStyle(15, Ink); small = TextStyle(12, Muted);
        heading = TextStyle(12, Accent, true); titleStyle = TextStyle(22, Ink, true);
        metric = TextStyle(39, Accent, true);
        button = ButtonStyle(new Color32(47, 67, 84, 255), new Color32(62, 87, 104, 255), Ink);
        selected = ButtonStyle(new Color32(43, 111, 94, 255), new Color32(52, 137, 111, 255), Color.white);
        primary = ButtonStyle(new Color32(45, 129, 103, 255), new Color32(56, 153, 121, 255), Color.white);
        input = new GUIStyle(GUI.skin.textField)
        {
            fontSize = 14,
            alignment = TextAnchor.MiddleLeft,
            padding = new RectOffset(8, 8, 2, 2)
        };
        input.normal.textColor = input.focused.textColor = Color.white;
    }

    private void OnDestroy()
    {
        foreach (var tex in uiTextures) if (tex != null) Destroy(tex);
    }

    private static void Fill(Rect r, Color c)
    {
        Color previous = GUI.color;
        GUI.color = c; GUI.DrawTexture(r, Texture2D.whiteTexture); GUI.color = previous;
    }

    private int Choices(float x, float y, float w, int value, string[] options)
    {
        float bw = (w - (options.Length - 1) * 4f) / options.Length;
        for (int i = 0; i < options.Length; i++)
            if (GUI.Button(new Rect(x + i * (bw + 4f), y, bw, 27), options[i], i == value ? selected : button)) value = i;
        return value;
    }

    private void Line(float x, float y, float w, string text, GUIStyle style)
    { GUI.Label(new Rect(x, y, w, 22), text, style); }

    private void Meter(float x, float y, float w, float fraction)
    {
        Fill(new Rect(x, y, w, 7), new Color32(49, 67, 82, 255));
        Fill(new Rect(x, y, w * Mathf.Clamp01(fraction), 7), Accent);
    }

    // Display controls are independent of simulation time (including pause).
    private int windowWidth = 1280, windowHeight = 720;

    private void ToggleDisplayMode()
    {
#if !UNITY_EDITOR
        if (Screen.fullScreenMode == FullScreenMode.Windowed)
        {
            windowWidth = Screen.width;
            windowHeight = Screen.height;
            Screen.fullScreenMode = FullScreenMode.FullScreenWindow;
        }
        else
        {
            Screen.SetResolution(windowWidth, windowHeight, FullScreenMode.Windowed);
        }
#endif
    }

    private void ExitDemo()
    {
#if UNITY_EDITOR
        UnityEditor.EditorApplication.isPlaying = false;
#else
        Application.Quit();
#endif
    }

    private void OnGUI()
    {
        if (!initialized) return;
        InitStyles();
        Matrix4x4 oldMatrix = GUI.matrix;
        // Scale to fit even when the Game view is small; no scroll needed.
        float scale = Mathf.Min(Screen.height / 720f, Screen.width / 1120f);
        if (scale <= 0f) return;
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
        float w = Screen.width / scale, h = Screen.height / scale;
        float left = 290, right = 290, rx = w - right, lx = 14, lw = left - 28, sx = rx + 16, sw = right - 32;
        Fill(new Rect(0, 0, w, 52), new Color32(15, 26, 36, 255));
        Fill(new Rect(0, 52, left, h - 52), Panel);
        Fill(new Rect(rx, 52, right, h - 52), Panel);
        Line(14, 14, 280, "SD LANDING", titleStyle);
        Line(300, 15, w - 600, "REINFORCEMENT LEARNING SIMULATOR", small);
        Line(rx + 12, 15, 102, "PPO / ONNX", heading);
#if UNITY_EDITOR
        GUI.enabled = false; // Display mode is only meaningful in a standalone player.
#endif
        if (GUI.Button(new Rect(w - 173, 12, 102, 28),
            Screen.fullScreenMode == FullScreenMode.Windowed ? "Full screen" : "Windowed", button))
            ToggleDisplayMode();
        GUI.enabled = true;
        if (GUI.Button(new Rect(w - 63, 12, 51, 28), "Exit", button)) ExitDemo();

        Line(lx, 63, lw, "EXPERIMENT SETTINGS", heading);
        Line(lx, 91, lw, "Drop height (m)", label);
        heightIndex = Choices(lx, 115, lw, heightIndex, new[] { "0.3", "0.5", "0.8" });
        Line(lx, 150, lw, "Head mass ratio", label);
        massIndex = Choices(lx, 174, lw, massIndex, new[] { "10%", "20%", "30%" });
        Line(lx, 205, lw, $"Head {masses[massIndex] / 10f:F1} kg  /  Torso {5.6f - masses[massIndex] / 10f:F1} kg", small);
        Line(lx, 230, lw, "Initial tilt", label);
        tiltMode = Choices(lx, 254, lw, tiltMode, new[] { "Random", "Fixed" });
        int val = tiltMode == 0 ? tilt : fixedTilt;
        Line(lx + 39, 285, lw - 78, (tiltMode == 0 ? "+/- " : "") + val + " deg", label);
        if (GUI.Button(new Rect(lx, 285, 31, 26), "-", button)) val--;
        if (GUI.Button(new Rect(lx + lw - 31, 285, 31, 26), "+", button)) val++;
        if (tiltMode == 0) tilt = Mathf.Clamp(val, 0, 20); else fixedTilt = Mathf.Clamp(val, -20, 20);
        if (tiltMode == 0)
        {
            int preset = tilt == 5 ? 0 : tilt == 10 ? 1 : tilt == 15 ? 2 : -1;
            int picked = Choices(lx, 316, lw, preset, new[] { "+/-5", "+/-10", "+/-15" });
            if (picked >= 0 && picked != preset) tilt = new[] { 5, 10, 15 }[picked];
        }
        else
        {
            int preset = fixedTilt == -10 ? 0 : fixedTilt == 0 ? 1 : fixedTilt == 10 ? 2 : -1;
            int picked = Choices(lx, 316, lw, preset, new[] { "-10", "0", "+10" });
            if (picked >= 0 && picked != preset) fixedTilt = new[] { -10, 0, 10 }[picked];
        }
        Line(lx, 352, 55, "Seed", label);
        seedText = GUI.TextField(new Rect(lx + 61, 351, lw - 61, 26), seedText, 12, input);
        Line(lx, 386, lw, "Policy", label);
        policyIndex = Choices(lx, 410, lw, policyIndex, new[] { "Trained PPO", "Zero Action" });
        Line(lx, 445, lw, "Episode count", label);
        limitIndex = Choices(lx, 469, lw, limitIndex, new[] { "10", "100", "Unlimited" });
        Line(lx, 504, lw, "Simulation speed (live)", label);
        speedIndex = Choices(lx, 528, lw, speedIndex, new[] { "0.5x", "1x", "2x", "5x" });
        bool validSeed = int.TryParse(seedText, NumberStyles.Integer, Inv, out _);
        GUI.enabled = validSeed && !restartRequested;
        if (GUI.Button(new Rect(lx, 570, lw, 36), "Apply & restart", primary)) restartRequested = true;
        GUI.enabled = !finished;
        if (GUI.Button(new Rect(lx, 614, (lw - 4) / 2, 29), paused ? "Resume" : "Pause", button)) paused = !paused;
        GUI.enabled = true;
        if (GUI.Button(new Rect(lx + (lw + 4) / 2, 614, (lw - 4) / 2, 29), "Defaults", button))
        {
            heightIndex = 0; massIndex = 1; tiltMode = 0; tilt = 10; fixedTilt = 0;
            policyIndex = 0; limitIndex = 1; seedText = "123"; speedIndex = 1;
        }
        Line(lx, 650, lw, validSeed ? "Apply starts a new run and clears stats." : "Invalid integer seed.", small);
        Line(lx, 674, lw, "Goal: 5 s continuous stable standing", small);

        Line(sx, 63, sw, "ACTIVE RUN", heading);
        Line(sx, 91, sw, $"{(activePpo ? "PPO" : "Zero Action")}  |  {activeHeight:F1} m  |  Head {activeMass:F0}%", label);
        Line(sx, 115, sw, $"Tilt {(activeRandom ? "+/- " : "")}{activeTilt:F0} deg  |  Seed {activeSeed}", small);
        Fill(new Rect(sx, 149, sw, 111), Card);
        Line(sx + 12, 157, sw - 24, "SUCCESS RATE", small);
        GUI.Label(new Rect(sx + 12, 181, sw - 24, 51), Completed == 0 ? "--" : $"{100f * successes / Completed:F1}%", metric);
        Meter(sx + 12, 241, sw - 24, Completed == 0 ? 0f : (float)successes / Completed);
        Line(sx, 273, sw, $"Completed  {Completed} / {(activeLimit == 0 ? "Unlimited" : activeLimit.ToString())}", label);
        if (activeLimit > 0) Meter(sx, 300, sw, (float)Completed / activeLimit);
        Line(sx, 318, sw, $"Success  {successes}    Failure  {failures}", label);
        Line(sx, 343, sw, $"Timeouts  {timeouts}", small);
        Line(sx, 378, sw, "STANDING TIME", heading);
        float st = finished ? lastStanding : agent.DemoStandingTime;
        Line(sx, 405, sw, $"{st:F2} / {agent.DemoTargetStandingTime:F2} s", label);
        Meter(sx, 432, sw, st / agent.DemoTargetStandingTime);
        Line(sx, 451, sw, $"Initial tilt: {agent.DemoInitialTilt:F2} deg", label);
        Line(sx, 477, sw, $"Episode time: {agent.DemoElapsedTime:F2} s", small);
        Line(sx, 506, sw, $"Last result: {lastResult}", label);
        Line(sx, 532, sw, $"Mean reward: {(Completed == 0 ? 0f : rewardTotal / Completed):F3}", label);
        Fill(new Rect(sx, 565, sw, 30), Card);
        Line(sx + 9, 569, sw - 18, finished ? "EVALUATION COMPLETE" : paused ? "PAUSED" : agent.DemoIsStable ? "STABLE" : "RUNNING", heading);
        GUI.enabled = Completed > 0;
        if (GUI.Button(new Rect(sx, 607, sw, 34), "Export CSV", button)) SaveCsv();
        GUI.enabled = true;
        if (!string.IsNullOrEmpty(notice))
        {
            var noticeStyle = new GUIStyle(small) { wordWrap = true, alignment = TextAnchor.UpperLeft };
            GUI.Label(new Rect(sx, 650, sw, h - 654), notice, noticeStyle);
        }
        GUI.matrix = oldMatrix;
    }
}
