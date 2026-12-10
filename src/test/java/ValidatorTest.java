import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.DynamicTest.dynamicTest;

import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Collection;
import java.util.List;
import java.util.stream.Stream;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.DynamicTest;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.TestFactory;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import parser.InputSpec;
import parser.LayerSpec;
import parser.Mode;
import parser.SynapseException;
import parser.Validator;
import spl.synapse.Activation;

public class ValidatorTest {

    @Test
    void testVaildTrain() {
        try {
            Path path = Paths.get("/workspace/src/test/resources/valid_train.json");
            InputSpec result = Validator.validate(path);
            Mode mode = Mode.fromJson("train");
            List<LayerSpec> layers = new ArrayList<LayerSpec>();
            layers.add(new LayerSpec(
                    new double[][] { { 0.5, -0.5, 1.0 }, { 0.5, 0.5, -1.0 } },
                    new double[][] { { 0, 0, 0.5 } },
                    Activation.RELU));
            layers.add(new LayerSpec(
                    new double[][] { { 1, -1 }, { -1, 1 } },
                    new double[][] { { 0.5, 0.5 } },
                    Activation.SOFTMAX));
            double[][] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
            int[] labels = { 0, 1, 1, 0 };
            double learningRate = 0.1;
            int epochs = 3;
            int batchSize = 3;
            InputSpec expected = InputSpec.forTraining(layers, inputs, labels, learningRate, epochs, batchSize);
            Assertions.assertEquals(expected, result, "Expected valid input spec");
        } catch (Exception e) {
            Assertions.fail("Expected valid parsing, but got an exception: " + e.getClass().getName());
        }
    }

    void testVaildInfer() {
        try {
            Path path = Paths.get("/workspace/src/test/resources/valid_infer.json");
            InputSpec result = Validator.validate(path);
            Mode mode = Mode.fromJson("infer");
            List<LayerSpec> layers = new ArrayList<LayerSpec>();
            layers.add(new LayerSpec(
                    new double[][] { { 0.5, -0.5, 1.0 }, { 0.5, 0.5, -1.0 } },
                    new double[][] { { 0, 0, 0.5 } },
                    Activation.RELU));
            layers.add(new LayerSpec(
                    new double[][] { { 1, -1 }, { -1, 1 } },
                    new double[][] { { 0.5, 0.5 } },
                    Activation.SOFTMAX));
            double[][] inputs = { { 0, 0 }, { 0, 1 }, { 1, 0 }, { 1, 1 } };
            InputSpec expected = InputSpec.forInference(layers, inputs);
            Assertions.assertEquals(expected, result, "Expected valid input spec");
        } catch (Exception e) {
            Assertions.fail("Expected valid parsing, but got an exception: " + e.getClass().getName());
        }
    }

    @Test
    @Tag("E1")
    void testFileCannotBeRead() {
        try {
            Path path = Paths.get("not_a_real_file.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException E1 to be thrown for a file that cannot be read");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.malformed();
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName());
        }
    }

    @Test
    @Tag("E1")
    void testNotValidJson() {
        try {
            Path path = Paths.get("src/test/resources/invalid_input_E1.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.malformed();
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n'
                    + e.getMessage());
        }
    }

    @Test
    @Tag("E1")
    @Tag("Structure Rules")
    void testMode() {
        try {
            Path path = Paths.get("src/test/resources/invalid_input_E1.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.malformed();
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n'
                    + e.getMessage());
        }
    }

    @Test
    @Tag("E1")
    @Tag("Structure Rules")
    void testLayers() {
        try {
            Path path = Paths.get("src/test/resources/invalid_input_E1.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.malformed();
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n'
                    + e.getMessage());
        }
    }

    @TestFactory
    @Tag("E1")
    @Tag("Structure Rules")
    Collection<DynamicTest> testTrainFields() {
        return generateFields(Mode.fromJson("train"))
                .map(input -> dynamicTest("Test train field: " + input, () -> testField(input, "train"))).toList();
    }

    @TestFactory
    @Tag("E1")
    @Tag("Structure Rules")
    Collection<DynamicTest> testInferFields() {
        return generateFields(Mode.fromJson("infer"))
                .map(input -> dynamicTest("Test infer field: " + input, () -> testField(input, "infer"))).toList();
    }

    private void testField(String field, String mode) {
        try {
            Path path = Paths.get("src/test/resources/invalid_field_" + field + "_" + mode + ".json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.malformed();
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n'
                    + e.getMessage());
        }
    }

    private Stream<String> generateFields(Mode mode) {
        return (mode == Mode.INFER) ? Stream.of("mode", "layers", "inputs")
                : Stream.of(
                        "mode",
                        "layers",
                        "inputs",
                        "labels",
                        "learningRate",
                        "epochs",
                        "batchSize");
    }

    @Test
    @Tag("E2")
    void testE2() {
        try {
            Path path = Paths.get("src/test/resources/invalid_input_E2.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for unknown Activation input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.unknownActivation(0, "gelu");
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n'
                    + e.getMessage());
        }
    }

}
