package spl.synapse;

import java.util.Arrays;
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
                final int BLOCK_SIZE = 32;

                int numMiniBatches = (numExamples + batchSize - 1) / batchSize;
                SharedMatrix[] A = new SharedMatrix[numLayers + 1];
                SharedMatrix[] Z = new SharedMatrix[numLayers + 1];
                SharedMatrix[] G = new SharedMatrix[numLayers + 1];
                SharedMatrix[] W = new SharedMatrix[numLayers + 1];
                SharedMatrix[] b = new SharedMatrix[numLayers + 1];
                SharedMatrix[] dW = new SharedMatrix[numLayers + 1];
                SharedMatrix[] db = new SharedMatrix[numLayers + 1];
                SharedMatrix[] epochLosses = new SharedMatrix[epochs];

                // init initial weights and biases once
                // so in future epochs they rely on updated values computed in the prev epoch
                for (int l = 1; l <= numLayers; l++) {
                        LayerSpec layer = layers.get(l - 1);
                        W[l] = new SharedMatrix(layer.getWeights());
                        b[l] = new SharedMatrix(layer.getBias());
                }

                // run the training loop for each epoch and mini-batch
                for (int epoch = 1; epoch <= epochs; epoch++) {
                        SharedMatrix losses = new SharedMatrix(numExamples, 1);

                        for (int mb = 0; mb < numMiniBatches; mb++) {
                                int startRow = mb * batchSize;
                                int endRow = Math.min(startRow + batchSize, numExamples); // not inclusive
                                int miniBatchRows = endRow - startRow;
                                A[0] = inputs.view(startRow, endRow - 1);
                                runner.setPosition(epoch, mb);

                                // 1. Forward pass: LINEAR and ACTIVATE for each layer l = 1..L
                                for (int l = 1; l <= numLayers; l++) {
                                        LayerSpec layer = layers.get(l - 1);
                                        Z[l] = new SharedMatrix(A[l - 1].length(), W[l].cols());
                                        A[l] = new SharedMatrix(Z[l].length(), Z[l].cols());

                                        int[] argmax = new int[miniBatchRows];
                                        runner.run(KernelType.LINEAR,
                                                        "layer[" + (l - 1) + "]",
                                                        miniBatchRows,
                                                        Kernels.linear(A[l - 1], W[l], b[l], Z[l]));

                                        runner.run(KernelType.ACTIVATE,
                                                        "layer[" + (l - 1) + "]",
                                                        miniBatchRows,
                                                        Kernels.activate(Z[l], A[l], layer.getActivation(), argmax));

                                }

                                // 2. Output loss and initial output gradient
                                runner.run(KernelType.LOSS,
                                                "loss",
                                                miniBatchRows,
                                                Kernels.loss(Z[numLayers], labels, startRow,
                                                                losses.view(startRow, endRow - 1)));

                                G[numLayers] = new SharedMatrix(miniBatchRows, A[numLayers].cols());
                                runner.run(KernelType.OUTGRAD, "output", miniBatchRows,
                                                Kernels.outgrad(A[numLayers], labels, startRow, G[numLayers]));

                                // 3. Backward pass and parameter updates from layer L down to 1
                                for (int l = numLayers; l > 0; l--) {
                                        int layerIndex = l - 1;
                                        LayerSpec layer = layers.get(layerIndex);
                                        dW[l] = new SharedMatrix(layer.getWeights());
                                        db[l] = new SharedMatrix(layer.getBias());
                                        int p = dW[l].length();
                                        runner.run(KernelType.WGRAD,
                                                        "layer[" + layerIndex + "]",
                                                        p,
                                                        Kernels.wgrad(A[l - 1], G[l], dW[l]));

                                        int blocksNum = (miniBatchRows + BLOCK_SIZE - 1) / BLOCK_SIZE;
                                        SharedMatrix blocks = new SharedMatrix(blocksNum, G[l].cols());
                                        runner.run(KernelType.BGRAD_PARTIAL,
                                                        "layer[" + layerIndex + "]",
                                                        blocksNum,
                                                        Kernels.bgradPartial(G[l], blocks));

                                        runner.run(KernelType.BGRAD_COMBINE,
                                                        "layer[" + layerIndex + "]",
                                                        db[l].cols(),
                                                        Kernels.bgradCombine(blocks, db[l]));

                                        if (l > 1) {
                                                G[l - 1] = new SharedMatrix(A[l].length(), W[l].length());
                                                runner.run(KernelType.BACKPROP,
                                                                "layer[" + layerIndex + "]",
                                                                miniBatchRows,
                                                                Kernels.backprop(G[l], W[l], Z[l - 1], A[l - 1],
                                                                                layers.get(layerIndex - 1)
                                                                                                .getActivation(),
                                                                                G[l - 1]));
                                        }

                                        runner.run(KernelType.UPDATE,
                                                        "layer[" + layerIndex + "]",
                                                        p + 1,
                                                        Kernels.update(W[l], b[l], dW[l], db[l],
                                                                        learningRate));
                                }

                        }

                        // End-of-epoch full loss aggregation
                        int blocksNum = (numExamples + BLOCK_SIZE - 1) / BLOCK_SIZE;
                        SharedMatrix blocks = new SharedMatrix(blocksNum, 1);
                        runner.run(
                                        KernelType.LOSS_PARTIAL,
                                        "loss",
                                        blocksNum,
                                        Kernels.lossPartial(losses, blocks));

                        runner.run(
                                        KernelType.LOSS_COMBINE,
                                        "loss",
                                        1,
                                        Kernels.lossCombine(blocks, numExamples, losses));
                        epochLosses[epoch - 1] = losses;
                }

                return OutputWriter.training(Arrays.asList(epochLosses), Arrays.asList(W).subList(1, W.length),
                                Arrays.asList(b).subList(1, b.length));
        }
}
