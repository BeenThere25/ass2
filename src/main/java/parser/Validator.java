package parser;

import java.nio.file.Path;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;

public final class Validator {

    Validator validator = new Validator();

    private Validator() {}

    public static InputSpec validate(Path inputFile) throws SynapseException {
        InputParser inputParser = new InputParser();
        JsonNode json = inputParser.parse(String.valueOf(inputFile));
        structureCheck(json);
        checkMatrix(json.get("inputs"));

        return null;
    }

    private static void structureCheck(JsonNode json) throws SynapseException {
        if (!json.isObject()) {
            throw SynapseException.malformed();
        }
        if ((!json.hasNonNull("mode")) || !(json.get("mode").equals(Mode.TRAIN.jsonName())
                || json.get("mode").equals(Mode.INFER.jsonName()))) {
            throw SynapseException.malformed();
        }
        if (!json.hasNonNull("layers")) {
            throw SynapseException.malformed();
        }
        ArrayNode layers = (ArrayNode) json.get("layers");
        for (int i = 0; i < layers.size(); i++) {
            JsonNode layer = layers.get(i);
            if (!layer.isObject() || !layer.hasNonNull("weights") || !layer.hasNonNull("bias")
                    || !layer.hasNonNull("activation") || !layer.get("activation").isTextual()
                    || !layer.hasNonNull("inputs")) {
                throw SynapseException.malformed();
            }
            if (json.get("mode").equals(Mode.TRAIN.jsonName()) &&
                    (!layer.hasNonNull("labels")
                            || !layer.hasNonNull("learningRate")
                            || !layer.hasNonNull("epochs")
                            || !layer.hasNonNull("batchSize"))) {
                throw SynapseException.malformed();
            }
        }
    }

    private static void checkMatrix(JsonNode matrix) throws SynapseException {

    }
}
