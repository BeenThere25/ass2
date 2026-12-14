package spl.synapse;

import java.util.List;

import memory.SharedMatrix;
import parser.InputSpec;
import parser.LayerSpec;
import parser.OutputWriter;
import parser.SynapseException;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Kernels;

// Training performs, for every epoch and every mini-batch:
// 1. the forward pass: LINEAR, ACTIVATE for each layer in order;
// 2. LOSS, then OUTGRAD;
// 3. for ℓ = L down to 1: WGRAD, BGRAD-PARTIAL, BGRAD-COMBINE, then BACKPROP if ℓ > 1,
// then UPDATE.
// This is 7L + 1 batches per mini-batch. At the end of every epoch it performs LOSS-PARTIAL and
// LOSS-COMBINE. A training run therefore consists of exactly
// E · (⌈N/S⌉ · (7L + 1) + 2)
// 
// batches, where E is epochs and S is batchSize; for the training example this is 96 batches. Table 5
// shows the batches of the first mini-batch of that example with n = 2 workers.
public final class Trainer {
        private final InputSpec spec;
        private final BatchRunner runner;

        public Trainer(InputSpec spec, BatchRunner runner) {
                this.spec = spec;
                this.runner = runner;

        }

        public String run() throws SynapseException, InterruptedException {
                // Runs full training across epochs and mini-batches using only InputSpec's real
                // methods

                int numExamples = spec.numExamples();
                int batchSize = spec.getBatchSize();
                int epochs = spec.getEpochs();
                int numLayers = spec.numLayers();
                double learningRate = spec.getLearningRate();
                SharedMatrix inputs = new SharedMatrix(spec.getInputs());
                int[] labels = spec.getLabels();
                List<LayerSpec> layers = spec.getLayers();
                SharedMatrix losses = new SharedMatrix(numExamples, epochs);
                SharedMatrix res = new SharedMatrix(numExamples, layers.get(0).outputWidth());
                List<SharedMatrix> weightsList = new java.util.ArrayList<>();
                List<SharedMatrix> biasesList = new java.util.ArrayList<>();
                List<SharedMatrix> epochLosses = new java.util.ArrayList<>();
               
                int numMiniBatches = (numExamples + batchSize - 1) / batchSize;

                // run the training loop for each epoch and mini-batch
                for (int epoch = 1; epoch <= epochs; epoch++) {

                        for (int mb = 0; mb < numMiniBatches; mb++) {
                                int startRow = mb * batchSize;
                                int endRow = Math.min(startRow + batchSize, numExamples);
                                int batchRows = endRow - startRow;
                                SharedMatrix A = inputs.view(startRow, endRow);
                                SharedMatrix Z = res.view(startRow, endRow);
                                runner.setPosition(epoch, mb);
                                
                                // 1. Forward pass: LINEAR and ACTIVATE for each layer l = 1..L
                                for (int l = 1; l <= numLayers; l++) {
                                        LayerSpec layerSpec = layers.get(l - 1);
                                        
                                        SharedMatrix weights = new SharedMatrix(layerSpec.getWeights());
                                        SharedMatrix bias = new SharedMatrix(layerSpec.getBias());
                                        weightsList.add(weights);
                                        biasesList.add(bias);

                                        int[] argmax = new int[batchRows];
                                        runner.run(
                                                        KernelType.LINEAR,
                                                        "layer_" + l,
                                                        batchRows,
                                                        Kernels.linear(A, weights, bias, Z));

                                        runner.run(
                                                        KernelType.ACTIVATE,
                                                        "layer_" + l,
                                                        batchRows,
                                                        Kernels.activate(Z, A, layerSpec.getActivation(), argmax));

                                        // Swap A and Z for next layer
                                        SharedMatrix temp = A;
                                        A = Z;
                                        Z = temp;
                                }

                                // 2. Output loss and initial output gradient
                                runner.run(
                                                KernelType.LOSS,
                                                "loss",
                                                batchRows,
                                                Kernels.loss(A, labels, epoch,
                                                                losses.view(startRow, endRow)));

                                runner.run(
                                                KernelType.OUTGRAD,
                                                "output",
                                                batchRows,
                                                Kernels.outgrad(A, labels, endRow, Z ));

                                // 3. Backward pass and parameter updates from layer L down to 1
                                for (int l = numLayers; l >= 1; l--) {
                                        
                                         LayerSpec layerSpec = layers.get(l - 1);
                                        int outCols = layerSpec.outputWidth();
                                        SharedMatrix weights = new SharedMatrix(layerSpec.getWeights());
                                        SharedMatrix bias = new SharedMatrix(layerSpec.getBias());


                                        runner.run(
                                                        KernelType.WGRAD,
                                                        "layer_" + l,
                                                        outCols,
                                                        Kernels.wgrad(Z, A, weights));

                                        runner.run(
                                                        KernelType.BGRAD_PARTIAL,
                                                        "layer_" + l,
                                                        batchRows,
                                                        Kernels.bgradPartial(Z, A));

                                        runner.run(
                                                        KernelType.BGRAD_COMBINE,
                                                        "layer_" + l,
                                                        outCols,
                                                        Kernels.bgradCombine(A, bias));

                                        if (l > 1) {
                                                runner.run(
                                                                KernelType.BACKPROP,
                                                                "layer_" + l,
                                                                batchRows,
                                                                Kernels.backprop(Z, weights ,A ,Z ,layerSpec.getActivation(),A));
                                        }

                                        runner.run(
                                                        KernelType.UPDATE,
                                                        "layer_" + l,
                                                        outCols,
                                                        Kernels.update(weights, bias, weights, bias, learningRate));
                                        SharedMatrix temp = A;
                                        A = Z;
                                        Z = temp;
                                }
                        }

                        // End-of-epoch full loss aggregation
                        runner.run(
                                        KernelType.LOSS_PARTIAL,
                                        "loss" ,
                                        numExamples,
                                        Kernels.lossPartial(losses, inputs));

                        runner.run(
                                        KernelType.LOSS_COMBINE,
                                        "loss" ,
                                        1,
                                        Kernels.lossCombine(inputs, numExamples, losses));
                        
                }
                
                return OutputWriter.training(epochLosses, weightsList, biasesList);
        }
}
