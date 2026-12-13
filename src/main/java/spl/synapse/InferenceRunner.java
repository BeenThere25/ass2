package spl.synapse;

import java.util.List;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import parser.SynapseException;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Kernels;
import spl.synapse.kernel.UnitRange;

public final class InferenceRunner {
    private InferenceRunner() {
        
    }

    public static String run(InputSpec spec, BatchRunner runner) throws SynapseException, InterruptedException {
   
   List<LayerSpec> layers = spec.getLayers();
        int numExamples = spec.numExamples();

        runner.setPosition(0, 0);
        SharedMatrix current = new SharedMatrix(spec.getInputs());

        for (int l = 0; l < layers.size(); l++) {
            LayerSpec layer = layers.get(l);
            int outWidth = layer.outputWidth();

            SharedMatrix w = new SharedMatrix(layer.getWeights());
            SharedMatrix b = new SharedMatrix(layer.getBias());
            SharedMatrix z = new SharedMatrix(numExamples, outWidth);
            SharedMatrix a = new SharedMatrix(numExamples, outWidth);

            boolean lastLayer = (l == layers.size() - 1);
            int[] argmax = lastLayer ? new int[numExamples] : null;
            String target = "layer:" + l;

            UnitRange linearBody = Kernels.linear(current, w, b, z);
            runner.run(KernelType.LINEAR, target, numExamples, linearBody);

            UnitRange activateBody = Kernels.activate(z, a, layer.getActivation(), argmax);
            runner.run(KernelType.ACTIVATE, target, numExamples, activateBody);

            current = a;

            if (lastLayer) {
                return OutputWriter.inference(current, argmax);
            }
        }

        throw SynapseException.malformed();
    }
    }

