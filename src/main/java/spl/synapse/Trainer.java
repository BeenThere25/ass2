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

                //SharedMatrix res = new SharedMatrix(numExamples, layers.get(0).outputWidth());
                SharedMatrix[] orgWeights = new SharedMatrix[numLayers]; // TODO: should be created inside an epoch
                                                                         // iteration?
                SharedMatrix[] orgA = new SharedMatrix[numLayers]; // TODO: should be created inside an epoch
                SharedMatrix[] orgZ = new SharedMatrix[numLayers]; // TODO: should be created inside an epoch
                                                                   // iteration?
                SharedMatrix[] orgBiases = new SharedMatrix[numLayers]; // TODO: should be created inside an epoch
                                                                        // iteration?
                SharedMatrix[] epochLosses = new SharedMatrix[epochs];

                int numMiniBatches = (numExamples + batchSize - 1) / batchSize;

                // run the training loop for each epoch and mini-batch
                for (int epoch = 1; epoch <= epochs; epoch++) {
                        SharedMatrix losses = new SharedMatrix(numExamples, 1);

                        for (int mb = 0; mb < numMiniBatches; mb++) {
                                int startRow = mb * batchSize;
                                int endRow = Math.min(startRow + batchSize, numExamples); // not inclusive
                                int miniBatchRows = endRow - startRow;
                                SharedMatrix A = inputs.view(startRow, endRow);
                                SharedMatrix Z = new SharedMatrix(layers.get(0).inputWidth(),
                                                layers.get(0).outputWidth()); // TODO: might need to be the size of
                                                                              // examples in rows - if not, need to
                                                                              // update in kernels
                                // SharedMatrix Z = res.view(startRow, endRow);
                                runner.setPosition(epoch, mb);

                                // 1. Forward pass: LINEAR and ACTIVATE for each layer l = 1..L
                                for (int l = 1; l <= numLayers; l++) {
                                        LayerSpec layerSpec = layers.get(l - 1);

                                        SharedMatrix weights = new SharedMatrix(layerSpec.getWeights());
                                        SharedMatrix bias = new SharedMatrix(layerSpec.getBias());
                                        orgWeights[l - 1] = weights;
                                        orgBiases[l - 1] = bias;

                                        int[] argmax = new int[miniBatchRows];
                                        runner.run(
                                                        KernelType.LINEAR,
                                                        "layer[" + l + "]",
                                                        miniBatchRows,
                                                        Kernels.linear(A, weights, bias, Z));

                                        runner.run(
                                                        KernelType.ACTIVATE,
                                                        "layer[" + l + "]",
                                                        miniBatchRows,
                                                        Kernels.activate(Z, A, layerSpec.getActivation(), argmax));

                                        if (l < numLayers) {
                                                Z = new SharedMatrix(layers.get(l + 1).inputWidth(),
                                                                layers.get(l + 1).outputWidth());
                                        }

                                        orgA[l - 1] = A;
                                        orgZ[l - 1] = Z;
                                }

                                // 2. Output loss and initial output gradient
                                runner.run(KernelType.LOSS,
                                                "loss",
                                                miniBatchRows,
                                                Kernels.loss(Z, labels, startRow, losses));

                                SharedMatrix G = new SharedMatrix(miniBatchRows, A.cols());
                                runner.run(KernelType.OUTGRAD, "output", miniBatchRows,
                                                Kernels.outgrad(A, labels, startRow, G));

                                // 3. Backward pass and parameter updates from layer L down to 1
                                for (int l = numLayers - 1; l >= 0; l--) {

                                        LayerSpec layerSpec = layers.get(l);
                                        int outCols = layerSpec.inputWidth();
                                        SharedMatrix dw = new SharedMatrix(layerSpec.getWeights());
                                        SharedMatrix db = new SharedMatrix(layerSpec.getBias());
                                        runner.run(KernelType.WGRAD,
                                                        "layer[" + l + "]",
                                                        outCols,
                                                        Kernels.wgrad(orgA[l], G, dw));

                                        int blocksNum = (miniBatchRows + BLOCK_SIZE - 1) / BLOCK_SIZE;
                                        SharedMatrix blocks = new SharedMatrix(blocksNum, G.cols());
                                        runner.run(KernelType.BGRAD_PARTIAL,
                                                        "layer[" + l + "]",
                                                        blocksNum,
                                                        Kernels.bgradPartial(G, blocks));

                                        runner.run(KernelType.BGRAD_COMBINE,
                                                        "layer[" + l + "]",
                                                        outCols,
                                                        Kernels.bgradCombine(blocks, db));

                                        if (l > 1) {
                                                SharedMatrix prevG = new SharedMatrix(miniBatchRows, dw.length());
                                                runner.run(KernelType.BACKPROP,
                                                                "layer[" + l + "]",
                                                                miniBatchRows,
                                                                Kernels.backprop(G, dw, orgZ[l - 1], orgA[l - 1],
                                                                                layerSpec.getActivation(), G));
                                                G = prevG;
                                        }

                                        runner.run(KernelType.UPDATE,
                                                        "layer[" + l + "]",
                                                        outCols + 1,
                                                        Kernels.update(orgWeights[l], orgBiases[l], dw, db,
                                                                        learningRate));

                                        LayerSpec newLayer = new LayerSpec(orgWeights[l].readRowMajor(),
                                                        orgBiases[l].readRowMajor(), layerSpec.getActivation());
                                        layers.set(l, newLayer);
                                }

                        }

                        // End-of-epoch full loss aggregation
                        // TODO: check number of units from forum
                        int blocksNum = (numMiniBatches + BLOCK_SIZE-1)/BLOCK_SIZE;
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
                }

                return OutputWriter.training(Arrays.asList(epochLosses), Arrays.asList(orgWeights), Arrays.asList(orgBiases));
        }
}
