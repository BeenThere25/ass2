
import static org.junit.jupiter.api.Assertions.assertAll;
import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;

import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.CsvSource;
import org.junit.jupiter.params.provider.ValueSource;
import org.junit.jupiter.api.function.Executable;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import parser.InputSpec;
import parser.LayerSpec;
import parser.Mode;
import parser.SynapseException;
import parser.Validator;
import spl.synapse.Activation;

public class ValidatorTest {

    private static final ObjectMapper MAPPER = new ObjectMapper();

    @TempDir
    Path tempDir;

    private ObjectNode loadBaseJson(Mode mode) throws IOException {
        String resourcePath = mode == Mode.TRAIN ? "/valid_train_2.json"
                : "/valid_infer.json";
        try (InputStream in = ValidatorTest.class.getResourceAsStream(resourcePath)) {
            if (in == null) {
                throw new IOException("Missing resource: " + resourcePath);
            }
            JsonNode tree = MAPPER.readTree(in);
            return ((ObjectNode) tree).deepCopy();
        }
    }

    private Path writeTempJson(String fileName, ObjectNode node) throws IOException {
        Path file = tempDir.resolve(fileName);
        byte[] bytes = MAPPER.writerWithDefaultPrettyPrinter()
                .writeValueAsString(node)
                .getBytes(StandardCharsets.UTF_8);
        Files.write(file, bytes);
        return file;
    }

    private SynapseException assertSynapseException(
            Executable block,
            String expectedCode,
            String expectedAt,
            String expectedMessage) {
        SynapseException ex = Assertions.assertThrows(SynapseException.class, block);
        Assertions.assertEquals(expectedCode, ex.getCode());
        Assertions.assertEquals(expectedAt, ex.getAt());
        Assertions.assertEquals(expectedMessage, ex.getMessage());
        return ex;
    }

    private SynapseException assertMalformed(Executable block) {
        return assertSynapseException(block, "E1", "", "malformed input");
    }

    private SynapseException assertBadHyperParameter(Executable block, String field) {
        return assertSynapseException(block, "E3", field, "bad hyper-parameter '" + field + "'");
    }

    private void assertEqualsInputSpec(InputSpec expected, InputSpec result) {
        assertAll("Expected valid input spec",
                () -> Assertions.assertEquals(expected.getMode(), result.getMode()),
                () -> Assertions.assertArrayEquals(expected.getInputs(), result.getInputs()),
                () -> Assertions.assertArrayEquals(expected.getLabels(), result.getLabels()),
                () -> Assertions.assertEquals(expected.getBatchSize(), result.getBatchSize()),
                () -> Assertions.assertEquals(expected.getEpochs(), result.getEpochs()),
                () -> Assertions.assertEquals(expected.getLearningRate(), result.getLearningRate()),
                () -> assertEqualsLayers(expected.getLayers(), result.getLayers())

        );
    }

    private void assertEqualsLayers(List<LayerSpec> expectedLayers, List<LayerSpec> actualLayers) {
        Assertions.assertEquals(expectedLayers.size(), actualLayers.size(), "Layer count mismatch");
        for (int i = 0; i < expectedLayers.size(); i++) {
            LayerSpec expLayer = expectedLayers.get(i);
            LayerSpec actLayer = actualLayers.get(i);
            int index = i;
            assertAll("Layer " + index,
                    () -> Assertions.assertArrayEquals(expLayer.getWeights(), actLayer.getWeights(),
                            "weights at layer " + index),
                    () -> Assertions.assertArrayEquals(expLayer.getBias(), actLayer.getBias(),
                            "bias at layer " + index),
                    () -> Assertions.assertEquals(expLayer.getActivation(), actLayer.getActivation(),
                            "activation at layer " + index));
        }
    }

    @Test
    void testValidTrain() throws Exception {
        Path path = Paths.get("src/test/resources/valid_train.json");
        InputSpec result = Validator.validate(path);
        List<LayerSpec> layers = new ArrayList<LayerSpec>();
        layers.add(new LayerSpec(
                new double[][] { { 0.5, -0.5, 1.0 }, { 0.5, 0.5, -1.0 } },
                new double[][] { { 0, 0, 0.5 } },
                Activation.RELU));
        layers.add(new LayerSpec(
                new double[][] { { 1, -1 }, { -1, 1 }, { 0.5, 0.5 } },
                new double[][] { { 0, 0 } },
                Activation.SOFTMAX));

        double[][] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
        int[] labels = { 0, 1, 1, 0 };
        double learningRate = 0.1;
        int epochs = 3;
        int batchSize = 3;

        InputSpec expected = InputSpec.forTraining(layers, inputs, labels, learningRate, epochs, batchSize);
        assertEqualsInputSpec(expected, result);
    }

    @Test
    void testVaildInfer() throws Exception {
        Path path = Paths.get("src/test/resources/valid_infer.json");
        InputSpec result = Validator.validate(path);
        List<LayerSpec> layers = new ArrayList<LayerSpec>();
        layers.add(new LayerSpec(
                new double[][] { { 0.5, -0.5, 1.0 }, { 0.5, 0.5, -1.0 } },
                new double[][] { { 0, 0, 0.5 } },
                Activation.RELU));
        layers.add(new LayerSpec(
                new double[][] { { 1, -1 }, { -1, 1 }, { 0.5, 0.5 } },
                new double[][] { { 0, 0 } },
                Activation.SOFTMAX));
        double[][] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
        InputSpec expected = InputSpec.forInference(layers, inputs);
        assertEqualsInputSpec(expected, result);
    }

    @Test
    @Tag("E1")
    @Tag("file-readability-and-parsing")
    void testMissingFile() {
        Path missingPath = tempDir.resolve("does_not_exist_E1.json");

        assertMalformed(() -> Validator.validate(missingPath));
    }

    @Test
    @Tag("E1")
    @Tag("file-readability-and-parsing")
    void testEmptyFile() throws IOException {
        Path path = tempDir.resolve("empty_E1.json");
        Files.write(path, new byte[0]);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("file-readability-and-parsing")
    void testMalformedJsonSyntax() throws IOException {
        Path path = tempDir.resolve("malformed_syntax_E1.json");
        Files.write(path, "{ \"mode\": \"train\", invalid".getBytes(StandardCharsets.UTF_8));

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("top-level-json-type")
    void testTopLevelArray() throws IOException {
        Path path = tempDir.resolve("top_level_array_E1.json");
        Files.write(path, "[1, 2, 3]".getBytes(StandardCharsets.UTF_8));

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("top-level-json-type")
    void testTopLevelNull() throws IOException {
        Path path = tempDir.resolve("top_level_null_E1.json");
        Files.write(path, "null".getBytes(StandardCharsets.UTF_8));

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("mode-field")
    void testMissingMode() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.remove("mode");
        Path path = writeTempJson("missing_mode_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("mode-field")
    void testInvalidModeValue() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.put("mode", "testing_is_fun");
        Path path = writeTempJson("invalid_mode_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("mode-field")
    void testNonStringMode() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.put("mode", 123);
        Path path = writeTempJson("non_string_mode_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    void testMissingInputs() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.remove("inputs");
        Path path = writeTempJson("missing_inputs_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testMissingLayers() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.remove("layers");
        Path path = writeTempJson("missing_layers_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testLayersNotArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.put("layers", "not-an-array");
        Path path = writeTempJson("layers_not_array_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testEmptyLayersArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.putArray("layers");
        Path path = writeTempJson("empty_layers_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testLayerElementNotObject() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode layers = MAPPER.createArrayNode();
        layers.add("invalid-layer");
        config.set("layers", layers);
        Path path = writeTempJson("layer_element_not_object_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testLayerMissingWeights() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(0)).remove("weights");
        Path path = writeTempJson("layer_missing_weights_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testLayerMissingBias() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(0)).remove("bias");
        Path path = writeTempJson("layer_missing_bias_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testLayerMissingActivation() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(0)).remove("activation");
        Path path = writeTempJson("layer_missing_activation_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E1")
    @Tag("layers-structure")
    void testLayerActivationNotString() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(0)).put("activation", 143);
        Path path = writeTempJson("layer_activation_not_string_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Tag("E1")
    @ParameterizedTest
    @ValueSource(strings = { "labels", "learningRate", "epochs", "batchSize" })
    void testMissingRequiredTrainFields(String field) throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.remove(field);
        Path path = writeTempJson("missing_" + field + "_E1.json", config);

        assertMalformed(() -> Validator.validate(path));
    }

    @Test
    @Tag("E2")
    void testE2() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(0)).put("activation", "galu");
        Path path = writeTempJson("E2.json", config);
        assertSynapseException(() -> Validator.validate(path),
                "E2", "layers[0].activation", "unknown activation 'galu'");
    }

    @ParameterizedTest
    @Tag("E3")
    @CsvSource({
            "learningRate, -0.1",
            "learningRate, 0",
            "epochs, 0",
            "epochs, -1",
            "epochs, 1.5",
            "batchSize, 0",
            "batchSize, -2",
            "batchSize, 2.5"
    })
    void testE3(String field, double value) throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.put(field, value);
        Path path = writeTempJson("invalid_field_" + field + ".json", config);
        assertBadHyperParameter(() -> Validator.validate(path), field);
    }

    @Test
    @Tag("E3")
    void testE3Order() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.put("learningRate", "0");
        config.put("epochs", "0");
        Path path = writeTempJson("E3_check_order.json", config);
        assertBadHyperParameter(() -> Validator.validate(path), "learningRate");
    }

    @Test
    @Tag("E4")
    void testLabelsLengthMisMatch() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode labels = config.get("labels").deepCopy();
        labels.add(0);
        labels.add(1);
        config.set("labels", labels);
        Path path = writeTempJson("labels_length_mismatch_E4.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E4", "labels", "labels do not match inputs");
    }

    @Test
    @Tag("E4")
    void testLabelOutOfRange() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode layers = (ArrayNode) config.get("layers");
        JsonNode lastLayer = layers.get(layers.size() - 1);
        int validRange = lastLayer.get("bias").get(0).size();

        ((ArrayNode) config.get("labels")).set(0, validRange);
        Path path = writeTempJson("label_out_of_range_E4.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E4", "labels[0]", "bad label");
    }

    @Test
    @Tag("E4")
    void testLabelOutOfRangeOrder() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode layers = (ArrayNode) config.get("layers");
        JsonNode lastLayer = layers.get(layers.size() - 1);
        int validRange = lastLayer.get("bias").get(0).size();

        ((ArrayNode) config.get("labels")).set(0, validRange);
        ((ArrayNode) config.get("labels")).set(1, validRange);
        Path path = writeTempJson("label_out_of_range_E4_order.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E4", "labels[0]", "bad label");
    }

    @Test
    @Tag("E5")
    void testSoftMaxBeforeLastLayer() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode layers = (ArrayNode) config.get("layers");
        int numOfLayers = layers.size();
        ((ObjectNode) layers.get(numOfLayers - 2)).put("activation", "softmax");
        Path path = writeTempJson("softmax_before_last_layer_E5.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E5", SynapseException.layerField(numOfLayers - 2, "activation"),
                "softmax must be the last activation");
    }

    @Test
    @Tag("E5")
    void testSoftMaxIsNotLastLayer() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode layers = (ArrayNode) config.get("layers");
        ObjectNode lastLayer = ((ObjectNode) layers.get(layers.size() - 1));
        lastLayer.put("activation", "relu");
        Path path = writeTempJson("softmax_not_last_layer_E5.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E5", SynapseException.layerField(layers.size() - 1, "activation"),
                "train requires a softmax output");
    }

    // A matrix is a non-empty array of non-empty arrays of numbers, all of the same
    // length; [[1, 2]]
    // is a 1 × 2 matrix, while [1, 2] is not a matrix. Other fields are ignored

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsNotAnArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.put("inputs", "not-a-matrix");
        Path path = writeTempJson("inputs_is_a_string.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsEmptyArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.putArray("inputs");
        Path path = writeTempJson("inputs_is_empty.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsIs1DArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        JsonNode firstInput = ((ArrayNode) config.get("inputs")).get(0);
        config.set("inputs", firstInput);
        Path path = writeTempJson("inputs_is_1D.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsRowNotAnArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode inputs = ((ArrayNode) config.get("inputs"));
        inputs.set(1, "not an array");
        Path path = writeTempJson("inputs_row_is_not_an_array.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsContainsEmptyRow() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode inputs = ((ArrayNode) config.get("inputs"));
        ((ArrayNode) inputs.get(1)).removeAll();
        Path path = writeTempJson("inputs_row_is_empty.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("inputs-E6")
    @Tag("E6")
    void testInputsNotSameLength() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode input = (ArrayNode) config.get("inputs").get(1);
        input.add(143);
        Path path = writeTempJson("inputs_rows_are_not_the_same_length.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("inputs-E6")
    @Tag("E6")
    void testInputsNonNumericElement() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode input = (ArrayNode) config.get("inputs").get(1);
        input.set(1, "143");
        Path path = writeTempJson("inputs_element_is_not_a_number.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsIsNull() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        config.putNull("inputs");
        Path path = writeTempJson("inputs_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsRowIsNull() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode inputs = (ArrayNode) config.get("inputs");
        inputs.set(1, MAPPER.nullNode());
        Path path = writeTempJson("inputs_row_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("inputs-E6")
    void testInputsNullElement() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ArrayNode input = (ArrayNode) config.get("inputs").get(1);
        input.set(1, MAPPER.nullNode());
        Path path = writeTempJson("inputs_element_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "inputs",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("weights-E6")
    void testWeightsIsNull() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(1)).putNull("weights");
        Path path = writeTempJson("weights_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].weights",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("weights-E6")
    void testWeightsRowIsNull() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode weights = (ArrayNode) layer.get("weights");
        weights.set(0, MAPPER.nullNode());
        Path path = writeTempJson("weights_row_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].weights",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("weights-E6")
    void testWeightsNullElement() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(1);
        ArrayNode weight = (ArrayNode) layer.get("weights").get(0);
        weight.set(1, MAPPER.nullNode());
        Path path = writeTempJson("weights_element_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].weights",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("bias-E6")
    void testBiasIsNull() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(1)).putNull("bias");
        Path path = writeTempJson("bias_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].bias",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("bias-E6")
    void testBiasRowIsNull() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode bias = (ArrayNode) layer.get("bias");
        bias.set(0, MAPPER.nullNode());
        Path path = writeTempJson("bias_row_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].bias",
                "invalid matrix");
    }

    @Test
    @Tag("E6")
    @Tag("bias-E6")
    void testBiasNullElement() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode biasRow = (ArrayNode) layer.get("bias").get(0);
        biasRow.set(0, MAPPER.nullNode());
        Path path = writeTempJson("bias_element_is_null.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].bias",
                "invalid matrix");
    }

    @Test
    @Tag("weights-E6")
    @Tag("E6")
    void testWeightsNotAnArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(1)).put("weights", "not-a-matrix");
        Path path = writeTempJson("weights_is_a_string.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].weights",
                "invalid matrix");
    }

    @Test
    @Tag("weights-E6")
    @Tag("E6")
    void testWeightsEmptyArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(1)).putArray("weights");
        Path path = writeTempJson("weights_is_empty.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].weights",
                "invalid matrix");
    }

    @Test
    @Tag("weights-E6")
    @Tag("E6")
    void testWeightsIs1DArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        JsonNode weight = layer.get("weights").get(1);
        layer.set("weights", weight);
        Path path = writeTempJson("weights_is_1D.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].weights",
                "invalid matrix");
    }

    @Test
    @Tag("weights-E6")
    @Tag("E6")
    void testWeightsRowNotAnArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode weights = (ArrayNode) layer.get("weights");
        weights.set(0, "weight");
        Path path = writeTempJson("weights_row_is_not_an_array.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].weights",
                "invalid matrix");
    }

    @Test
    @Tag("weights-E6")
    @Tag("E6")
    void testWeightsContainsEmptyRow() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode weights = (ArrayNode) layer.get("weights");
        ((ArrayNode) weights.get(0)).removeAll();
        Path path = writeTempJson("weights_row_is_empty.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].weights",
                "invalid matrix");
    }

    @Test
    @Tag("weights-E6")
    @Tag("E6")
    void testWeightsNotSameLength() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(1);
        ArrayNode weight = (ArrayNode) layer.get("weights").get(0);
        weight.add(142);
        Path path = writeTempJson("weights_rows_are_not_the_same_length.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].weights",
                "invalid matrix");
    }

    @Test
    @Tag("weights-E6")
    @Tag("E6")
    void testWeightsNonNumericElement() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(1);
        ArrayNode weight = (ArrayNode) layer.get("weights").get(0);
        weight.set(1, "142");
        Path path = writeTempJson("weights_element_is_not_a_number.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].weights",
                "invalid matrix");
    }

    @Test
    @Tag("bias-E6")
    @Tag("E6")
    void testBiasNotAnArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(1)).put("bias", "not-a-matrix");
        Path path = writeTempJson("bias_is_a_string.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].bias",
                "invalid matrix");
    }

    @Test
    @Tag("bias-E6")
    @Tag("E6")
    void testBiasEmptyArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ((ObjectNode) config.get("layers").get(1)).putArray("bias");
        Path path = writeTempJson("bias_is_empty.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[1].bias",
                "invalid matrix");
    }

    @Test
    @Tag("bias-E6")
    @Tag("E6")
    void testBiasIs1DArray() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        JsonNode biasRow = layer.get("bias").get(0);
        layer.set("bias", biasRow);
        Path path = writeTempJson("bias_is_1D.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].bias",
                "invalid matrix");
    }

    @Test
    @Tag("bias-E6")
    @Tag("E6")
    void testBiasContainsEmptyRow() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode biasRow = (ArrayNode) layer.get("bias").get(0);
        biasRow.removeAll();
        Path path = writeTempJson("bias_row_is_empty.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].bias",
                "invalid matrix");
    }

    @Test
    @Tag("bias-E6")
    @Tag("E6")
    void testBiasNonNumericElement() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode biasRow = (ArrayNode) layer.get("bias").get(0);
        biasRow.set(0, "NaN");
        Path path = writeTempJson("bias_element_is_not_a_number.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].bias",
                "invalid matrix");
    }

    @Test
    @Tag("bias-E6")
    @Tag("E6")
    void testBiasRowsNotSameLength() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode bias = (ArrayNode) layer.get("bias");
        bias.addArray();
        ((ArrayNode) bias.get(1)).add(1);
        Path path = writeTempJson("bias_rows_are_not_the_same_length.json", config);

        assertSynapseException(() -> Validator.validate(path),
                "E6", "layers[0].bias",
                "invalid matrix");
    }

    @Tag("E7")
    @Test
    void testFirstLayerWeightsDimensionsMismatch() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode firstLayer = (ObjectNode) ((ArrayNode) config.get("layers")).get(0);
        ArrayNode weights = (ArrayNode) firstLayer.get("weights");
        weights.add(weights.get(0));

        Path path = writeTempJson("weights_of_1st_layer_doesn't_match_inputs.json", config);
        assertSynapseException(() -> Validator.validate(path),
                "E7", SynapseException.layerField(0, "weights"),
                "dimension mismatch: expected " + (weights.size() - 1) + " rows, got " + weights.size());

    }

    @Tag("E7")
    @Test
    void testLayerWeightsDimensionsMismatch() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(1);
        ArrayNode weights = (ArrayNode) layer.get("weights");
        weights.add(weights.get(0));

        Path path = writeTempJson("weights_of_2nd_layer_doesn't_match_inputs.json", config);
        assertSynapseException(() -> Validator.validate(path),
                "E7", SynapseException.layerField(1, "weights"),
                "dimension mismatch: expected " + (weights.size() - 1) + " rows, got " + weights.size());
    }

    @Tag("E7")
    @Test
    void testBiasMoreThanOneRow() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(1);
        ArrayNode bias = (ArrayNode) layer.get("bias");
        bias.add(bias.get(0));

        Path path = writeTempJson("bias_is_more_than_one_row.json", config);
        assertSynapseException(() -> Validator.validate(path),
                "E7", SynapseException.layerField(1, "bias"),
                "dimension mismatch: expected (1x" + bias.get(0).size() + "), got (" + 2 + "x" + bias.get(0).size()
                        + ")");
    }

    @Tag("E7")
    @Test
    void testBiasWidthMismatch() throws IOException {
        ObjectNode config = loadBaseJson(Mode.TRAIN);
        ObjectNode layer = (ObjectNode) ((ArrayNode) config.get("layers")).get(1);
        ArrayNode bias = (ArrayNode) layer.get("bias");
        ((ArrayNode) bias.get(0)).add(0);

        Path path = writeTempJson("bias_width_mismatch.json", config);
        assertSynapseException(() -> Validator.validate(path),
                "E7", SynapseException.layerField(1, "bias"),
                "dimension mismatch: expected (1x" + (bias.get(0).size() - 1) + "), got (" + 1 + "x"
                        + bias.get(0).size()
                        + ")");
    }
}
