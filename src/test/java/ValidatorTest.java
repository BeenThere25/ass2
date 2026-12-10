import java.nio.file.Path;

import org.junit.jupiter.api.Assertions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.params.ParameterizedTest;
import org.junit.jupiter.params.provider.ValueSource;

import parser.InputSpec;
import parser.SynapseException;
import parser.Validator;

public class ValidatorTest {

    @Test
    void exampleTest() {
        // int result = someMethod();
        Assertions.assertEquals(42, "", "The result should be 42");
    }

    @Test
    void testE1() {
        try {
            Path path = Path.of("src/test/resources/invalid_input_E1.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            //TODO: build an error object to compare to
            // for E5: {"error": {"code": "E5", "at": "layers[0].activation", "message": "softmax must be the last activation"}}
            Assertions.assertEquals(e.getCode(), "E1", "Expected error code E1 for malformed input");
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName());
        }
    }

    @Test
    void testE2() {
        try {
            Path path = Path.of("src/test/resources/invalid_input_E2.json");
            InputSpec spec = Validator.validate(path);
            Assertions.fail("Expected SynapseException to be thrown for malformed input");
        } catch (SynapseException e) {
            Assertions.assertEquals(e.getCode(), "E2", "Expected error code E2 for malformed input");
        } catch (Exception e) {
            Assertions.fail("Expected SynapseException, but got a different exception: " + e.getClass().getName());
        }
    }

}
