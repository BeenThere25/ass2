import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Tag;
import org.junit.jupiter.api.Test;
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
            Path path = Path.of("src/test/resources/valid_input.json");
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
            Path path = Path.of("src/test/resources/valid_input.json");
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
            Path path = Path.of("src/test/resources/invalid_input_E1.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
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
            Path path = Path.of("src/test/resources/invalid_input_E1.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.malformed();
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n' + e.getMessage());
        }
    }

    @Test
    @Tag("E1")
    void testStructureRules() {
        try {
            Path path = Path.of("src/test/resources/invalid_input_E1.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.malformed();
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n' + e.getMessage());
        }
    }

    @Test
    @Tag("E2")
    void testE2() {
        try {
            Path path = Path.of("src/test/resources/invalid_input_E2.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            SynapseException expected = SynapseException.unknownActivation(1, "unknown_activation");
            // TODO: replace with actual layer index and activation name from the test input
            Assertions.assertEquals(expected, e, e.getMessage());
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName() + '\n' + e.getMessage());
        }
    }

}
