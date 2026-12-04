using System;
using System.Collections.Generic;
using UnityEngine;
using Unity.InferenceEngine;
using Unity.MLAgents.Actuators;

// Runs the exported deterministic PPO policy, not the ML-Agents model format.
// Input [1,29], output [1,6]. The ONNX already expands symmetric actions.
public sealed class LandingInference : MonoBehaviour
{
    [SerializeField] private ModelAsset policyModel;
    private Worker worker;
    private readonly float[] observations = new float[29];
    private bool loggedFirstAction;

    public void Predict(IReadOnlyList<float> state, ActionSegment<float> actions)
    {
        if (!isActiveAndEnabled)
            throw new InvalidOperationException("LandingInference must be enabled.");
        if (state == null || state.Count != observations.Length || actions.Length != 6)
            throw new InvalidOperationException("Expected 29 observations and 6 actions.");

        for (int i = 0; i < observations.Length; i++)
        {
            float value = state[i];
            if (float.IsNaN(value) || float.IsInfinity(value))
                throw new InvalidOperationException($"Invalid observation {i}: {value}");
            observations[i] = value;
        }

        if (worker == null)
        {
            if (policyModel == null)
                throw new InvalidOperationException("Assign SDLandingPolicy.onnx to Policy Model.");
            worker = new Worker(ModelLoader.Load(policyModel), BackendType.CPU);
        }

        using (var input = new Tensor<float>(new TensorShape(1, 29), observations))
        {
            worker.Schedule(input);
            var output = worker.PeekOutput() as Tensor<float>;
            if (output == null)
                throw new InvalidOperationException("Expected a float32 ONNX output.");
            // PeekOutput is worker-owned. Dispose only our readback copy.
            using (var result = output.ReadbackAndClone())
            {
                if (result.shape.rank != 2 || result.shape[0] != 1 || result.shape[1] != 6)
                    throw new InvalidOperationException($"Expected output [1,6], got {result.shape}.");
                for (int i = 0; i < 6; i++)
                {
                    float value = result[i];
                    if (float.IsNaN(value) || float.IsInfinity(value) || Mathf.Abs(value) > 1.00001f)
                        throw new InvalidOperationException($"Invalid ONNX action {i}: {value}");
                    actions[i] = Mathf.Clamp(value, -1f, 1f);
                }
                for (int i = 0; i < 3; i++)
                    if (Mathf.Abs(actions[i] - actions[i + 3]) > 1e-5f)
                        throw new InvalidOperationException("ONNX output is not symmetric.");
            }
        }

        if (!loggedFirstAction)
        {
            Debug.Log($"ONNX PPO ready | Observation: {state.Count} | Action: {actions.Length} | " +
                      $"Hip: {actions[0]:F6}, Knee: {actions[1]:F6}, Ankle: {actions[2]:F6}", this);
            loggedFirstAction = true;
        }
    }

    private void OnDisable()
    {
        worker?.Dispose();
        worker = null;
        loggedFirstAction = false;
    }
}
