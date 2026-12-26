import org.junit.jupiter.api.Test;

import parser.InputSpec;
import parser.LayerSpec;
import parser.SchedulingLog;
import scheduling.TiredExecutor;
import spl.synapse.Activation;
import spl.synapse.BatchRunner;
import spl.synapse.Trainer;

import java.io.IOException;
import java.math.BigDecimal;
import java.math.RoundingMode;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

public class TrainerTest {

    // Tolerance matching OutputWriter / NumberFormatter (6 decimal places, HALF_UP)
    private static final double EPS = 1e-6;

    // Helper matching NumberFormatter.format(double) rounding behavior
    private static double round6(double v) {
        BigDecimal rounded = BigDecimal.valueOf(v).setScale(6, RoundingMode.HALF_UP);
        return rounded.doubleValue();
    }

    // -------------------------------------------------------------------------
    // 1. Hand-computed 1-layer, 1-epoch, 1-batch test (L=1, N=2, B=2, d_in=2,
    // d_out=2)
    // -------------------------------------------------------------------------
    @Test
    void testSingleLayerSingleEpochMatchesHandComputation() {
        double[][] inputs = {
                { 1.0, 0.0 },
                { 0.0, 1.0 }
        };
        int[] labels = { 0, 1 };

        // Zero-initialized W and b make softmax uniform: P = [[0.5, 0.5], [0.5, 0.5]]
        double[][] w0 = {
                { 0.0, 0.0 },
                { 0.0, 0.0 }
        };
        double[][] b0 = {
                { 0.0, 0.0 }
        };
        double eta = 0.5;

        RunResult res = runTraining(
                inputs, labels,
                Collections.singletonList(w0),
                Collections.singletonList(b0),
                Collections.singletonList("softmax"),
                /* batchSize= */ 2,
                /* epochs= */ 1,
                eta,
                /* threads= */ 1);

        // Expected loss = -ln(0.5) = ln(2), rounded to 6 decimal places by NumberFormatter
        double expectedLoss = round6(StrictMath.log(2.0));
        assertEquals(1, res.epochLosses.length);
        assertEquals(expectedLoss, res.epochLosses[0], EPS);

        // G = (P - Y) / B = [[-0.25, 0.25], [0.25, -0.25]]
        // dW = A0^T * G = I * G = [[-0.25, 0.25], [0.25, -0.25]]
        // W_new = W - 0.5 * dW = [[0.125, -0.125], [-0.125, 0.125]]
        double[][] expectedW = {
                { 0.125, -0.125 },
                { -0.125, 0.125 }
        };
        // db = col sums of G = [0.0, 0.0] -> b_new stays [0.0, 0.0]
        double[][] expectedB = {
                { 0.0, 0.0 }
        };

        assertMatrixEquals(expectedW, res.finalWeights.get(0), EPS);
        assertMatrixEquals(expectedB, res.finalBiases.get(0), EPS);
    }

    // -------------------------------------------------------------------------
    // 2. Inputs (A_0) remain unchanged across multiple epochs & loss decreases
    // -------------------------------------------------------------------------
    @Test
    void testInputsImmutableAndLossDecreasesAcrossEpochs() {
        double[][] inputs = {
                { 1.0, 0.0 },
                { 0.0, 1.0 },
                { 1.0, 0.2 },
                { 0.2, 1.0 }
        };
        double[][] inputsSnapshot = deepCopy(inputs);
        int[] labels = { 0, 1, 0, 1 };

        double[][] w0 = {
                { 0.1, -0.1 },
                { -0.1, 0.1 }
        };
        double[][] b0 = {
                { 0.0, 0.0 }
        };

        RunResult res = runTraining(
                inputs, labels,
                Collections.singletonList(w0),
                Collections.singletonList(b0),
                Collections.singletonList("softmax"),
                /* batchSize= */ 2,
                /* epochs= */ 5,
                /* learningRate= */ 0.5,
                /* threads= */ 2);

        assertEquals(5, res.epochLosses.length);
        assertTrue(res.epochLosses[4] < res.epochLosses[0],
                "Expected loss to decrease from epoch 0 to epoch 4");
        assertMatrixEquals(inputsSnapshot, inputs, 0.0);
        assertMatrixEquals(inputsSnapshot, res.finalInputs, 0.0);
    }

    // -------------------------------------------------------------------------
    // 3. Non-divisible mini-batches + multi-block reductions (N=35, B=33)
    // Ensures ceil(N/32) == 2 and ceil(B/32) == 2 are both exercised.
    // -------------------------------------------------------------------------
    @Test
    void testNonDivisibleMiniBatchesAndMultiBlockDeterminism() {
        int n = 35;
        int dIn = 3;
        int dHidden = 4;
        int dOut = 3;

        double[][] inputs = makeDeterministicInputs(n, dIn);
        int[] labels = new int[n];
        for (int i = 0; i < n; i++) {
            labels[i] = i % dOut;
        }

        double[][] w1 = makeDeterministicMatrix(dIn, dHidden, 0.05);
        double[][] b1 = makeDeterministicMatrix(1, dHidden, 0.01);
        double[][] w2 = makeDeterministicMatrix(dHidden, dOut, 0.05);
        double[][] b2 = makeDeterministicMatrix(1, dOut, -0.01);

        RunResult singleThread = runTraining(
                deepCopy(inputs), labels.clone(),
                Arrays.asList(deepCopy(w1), deepCopy(w2)),
                Arrays.asList(deepCopy(b1), deepCopy(b2)),
                Arrays.asList("relu", "softmax"),
                /* batchSize= */ 33, // batches of 33 and 2
                /* epochs= */ 3,
                /* learningRate= */ 0.1,
                /* threads= */ 1);

        RunResult multiThread = runTraining(
                deepCopy(inputs), labels.clone(),
                Arrays.asList(deepCopy(w1), deepCopy(w2)),
                Arrays.asList(deepCopy(b1), deepCopy(b2)),
                Arrays.asList("relu", "softmax"),
                /* batchSize= */ 33,
                /* epochs= */ 3,
                /* learningRate= */ 0.1,
                /* threads= */ 4);

        // Bit-for-bit equality across thread counts
        assertArrayEquals(singleThread.epochLosses, multiThread.epochLosses);
        for (int l = 0; l < singleThread.finalWeights.size(); l++) {
            assertMatrixBitEqual(singleThread.finalWeights.get(l), multiThread.finalWeights.get(l));
            assertMatrixBitEqual(singleThread.finalBiases.get(l), multiThread.finalBiases.get(l));
        }
    }

    // -------------------------------------------------------------------------
    // 4. Minimal boundary case: N = 1, B = 1, L = 2 (every kernel has first == last
    // == 0)
    // -------------------------------------------------------------------------
    @Test
    void testSingleExampleSingleBatchBoundary() {
        double[][] inputs = { { 2.0, -1.0 } };
        int[] labels = { 1 };

        double[][] w1 = { { 0.5, -0.5 }, { 0.2, 0.3 } };
        double[][] b1 = { { 0.1, -0.1 } };
        double[][] w2 = { { 0.4, -0.2 }, { -0.3, 0.6 } };
        double[][] b2 = { { 0.0, 0.0 } };

        RunResult res1 = runTraining(
                deepCopy(inputs), labels.clone(),
                Arrays.asList(deepCopy(w1), deepCopy(w2)),
                Arrays.asList(deepCopy(b1), deepCopy(b2)),
                Arrays.asList("sigmoid", "softmax"),
                /* batchSize= */ 1,
                /* epochs= */ 2,
                /* learningRate= */ 0.2,
                /* threads= */ 1);

        RunResult res4 = runTraining(
                deepCopy(inputs), labels.clone(),
                Arrays.asList(deepCopy(w1), deepCopy(w2)),
                Arrays.asList(deepCopy(b1), deepCopy(b2)),
                Arrays.asList("sigmoid", "softmax"),
                /* batchSize= */ 1,
                /* epochs= */ 2,
                /* learningRate= */ 0.2,
                /* threads= */ 4);

        assertEquals(2, res1.epochLosses.length);
        assertTrue(Double.isFinite(res1.epochLosses[0]));
        assertTrue(Double.isFinite(res1.epochLosses[1]));
        assertArrayEquals(res1.epochLosses, res4.epochLosses);
    }

    // -------------------------------------------------------------------------
    // 5. E8: Non-finite values during training must throw ArithmeticException
    // -------------------------------------------------------------------------
    @Test
    void testNonFiniteUpdateThrowsArithmeticException() {
        double[][] inputs = {
                { 1.0, 1.0 },
                { 1.0, -1.0 }
        };
        int[] labels = { 0, 1 };

        double[][] w0 = {
                { 1e300, -1e300 },
                { -1e300, 1e300 }
        };
        double[][] b0 = {
                { 0.0, 0.0 }
        };

        assertThrows(ArithmeticException.class, () -> runTraining(
                inputs, labels,
                Collections.singletonList(w0),
                Collections.singletonList(b0),
                Collections.singletonList("softmax"),
                /* batchSize= */ 2,
                /* epochs= */ 1,
                /* learningRate= */ 1e300,
                /* threads= */ 2));
    }

    // =========================================================================
    // Helpers — adapt this section to your exact Trainer / SharedMatrix API
    // =========================================================================

    private static final class RunResult {
        final double[] epochLosses;
        final double[][] finalInputs;
        final List<double[][]> finalWeights;
        final List<double[][]> finalBiases;

        RunResult(double[] epochLosses, double[][] finalInputs,
                List<double[][]> finalWeights, List<double[][]> finalBiases) {
            this.epochLosses = epochLosses;
            this.finalInputs = finalInputs;
            this.finalWeights = finalWeights;
            this.finalBiases = finalBiases;
        }
    }

    private static RunResult runTraining(
            double[][] inputs,
            int[] labels,
            List<double[][]> weights,
            List<double[][]> biases,
            List<String> activations,
            int batchSize,
            int epochs,
            double learningRate,
            int threads) {

        TiredExecutor executor = null;
        SchedulingLog log = null;
        Path tempLog = null;
        try {
            List<LayerSpec> layerSpecs = new ArrayList<>();
            for (int l = 0; l < weights.size(); l++) {
                Activation act = Activation.valueOf(activations.get(l).toUpperCase());
                layerSpecs.add(new LayerSpec(weights.get(l), biases.get(l), act));
            }

            InputSpec spec = InputSpec.forTraining(
                    layerSpecs, inputs, labels, learningRate, epochs, batchSize);

            tempLog = Files.createTempFile("trainer-test-", ".csv");
            log = new SchedulingLog(tempLog);

            executor = new TiredExecutor(threads);
            BatchRunner runner = new BatchRunner(executor, threads, log);
            Trainer trainer = new Trainer(spec, runner);

            String json = trainer.run();
            return parseTrainingJson(json, inputs);
        } catch (RuntimeException e) {
            throw e;
        } catch (Exception e) {
            throw new RuntimeException(e);
        } finally {
            if (log != null) {
                try {
                    log.close();
                } catch (IOException ignored) {
                }
            }
            if (tempLog != null) {
                try {
                    Files.deleteIfExists(tempLog);
                } catch (IOException ignored) {
                }
            }
            if (executor != null) {
                try {
                    executor.shutdown();
                } catch (Exception ignored) {
                }
            }
        }
    }

    private static RunResult parseTrainingJson(String json, double[][] originalInputs) {
        String s = json.replaceAll("\\s+", "");

        int lossStart = s.indexOf("\"loss\":[") + "\"loss\":[".length();
        int lossEnd = s.indexOf(']', lossStart);
        String[] lossTokens = s.substring(lossStart, lossEnd).split(",");
        double[] epochLosses = new double[lossTokens.length];
        for (int i = 0; i < lossTokens.length; i++) {
            epochLosses[i] = Double.parseDouble(lossTokens[i]);
        }

        List<double[][]> finalWeights = new ArrayList<>();
        List<double[][]> finalBiases = new ArrayList<>();
        int pos = s.indexOf("\"layers\":[");
        while (true) {
            int wIdx = s.indexOf("\"weights\":", pos);
            if (wIdx == -1)
                break;
            int wStart = wIdx + "\"weights\":".length();
            int wEnd = findMatchingBracket(s, wStart);
            finalWeights.add(parseMatrix(s.substring(wStart, wEnd + 1)));

            int bIdx = s.indexOf("\"bias\":", wEnd);
            int bStart = bIdx + "\"bias\":".length();
            int bEnd = findMatchingBracket(s, bStart);
            finalBiases.add(parseMatrix(s.substring(bStart, bEnd + 1)));

            pos = bEnd;
        }

        return new RunResult(epochLosses, deepCopy(originalInputs), finalWeights, finalBiases);
    }

    private static int findMatchingBracket(String s, int openIdx) {
        int depth = 0;
        for (int i = openIdx; i < s.length(); i++) {
            char c = s.charAt(i);
            if (c == '[')
                depth++;
            else if (c == ']') {
                depth--;
                if (depth == 0)
                    return i;
            }
        }
        throw new IllegalArgumentException("Unmatched bracket in JSON: " + s);
    }

    private static double[][] parseMatrix(String matStr) {
        String inner = matStr.substring(1, matStr.length() - 1);
        List<double[]> rows = new ArrayList<>();
        int pos = 0;
        while (pos < inner.length()) {
            int rStart = inner.indexOf('[', pos);
            if (rStart == -1)
                break;
            int rEnd = inner.indexOf(']', rStart);
            String[] nums = inner.substring(rStart + 1, rEnd).split(",");
            double[] row = new double[nums.length];
            for (int j = 0; j < nums.length; j++) {
                row[j] = Double.parseDouble(nums[j]);
            }
            rows.add(row);
            pos = rEnd + 1;
        }
        return rows.toArray(new double[0][]);
    }

    private static void assertMatrixEquals(double[][] expected, double[][] actual, double eps) {
        assertEquals(expected.length, actual.length, "Row count mismatch");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i].length, actual[i].length, "Col count mismatch at row " + i);
            for (int j = 0; j < expected[i].length; j++) {
                assertEquals(expected[i][j], actual[i][j], eps,
                        "Mismatch at (" + i + ", " + j + ")");
            }
        }
    }

    private static void assertMatrixBitEqual(double[][] expected, double[][] actual) {
        assertEquals(expected.length, actual.length, "Row count mismatch");
        for (int i = 0; i < expected.length; i++) {
            assertEquals(expected[i].length, actual[i].length, "Col count mismatch at row " + i);
            for (int j = 0; j < expected[i].length; j++) {
                assertEquals(
                        Double.doubleToLongBits(expected[i][j]),
                        Double.doubleToLongBits(actual[i][j]),
                        "Bit mismatch at (" + i + ", " + j + "): expected=" + expected[i][j] + " actual="
                                + actual[i][j]);
            }
        }
    }

    private static double[][] deepCopy(double[][] src) {
        double[][] copy = new double[src.length][];
        for (int i = 0; i < src.length; i++) {
            copy[i] = Arrays.copyOf(src[i], src[i].length);
        }
        return copy;
    }

    private static double[][] makeDeterministicInputs(int rows, int cols) {
        double[][] m = new double[rows][cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                m[i][j] = ((i * 7 + j * 13) % 11 - 5) * 0.1;
            }
        }
        return m;
    }

    private static double[][] makeDeterministicMatrix(int rows, int cols, double scale) {
        double[][] m = new double[rows][cols];
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                m[i][j] = ((i * 5 - j * 3) % 7) * scale;
            }
        }
        return m;
    }
}
