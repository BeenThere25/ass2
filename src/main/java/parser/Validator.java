package parser;

import java.nio.file.Path;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;

public final class Validator {

    Validator validator = new Validator();

    private Validator() {
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        InputParser inputParser = new InputParser();
        JsonNode json = inputParser.parse(String.valueOf(inputFile));
        structureCheck(json);
        checkMatrix(json.get("inputs"), "inputs");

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
        if (!layers.isArray() || layers.isEmpty()) {
            throw SynapseException.malformed();
        }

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

    private static void checkMatrix(JsonNode matrix, String location) throws SynapseException {
        if (!matrix.isArray()) {
            throw SynapseException.invalidMatrix(location);
        }

        if (matrix.isEmpty()) {
            throw SynapseException.invalidMatrix(location);
        }

        // check 2D array
        for (int i = 0; i < matrix.size(); i++) {
            ArrayNode currRow = (ArrayNode) matrix.get(i);
            if (!currRow.isArray()) {
                throw SynapseException.invalidMatrix(location);
            }
        }

        // check same-length not empty rows
        int width = matrix.get(0).size();
        if (width == 0) {
            throw SynapseException.invalidMatrix(location);
        }

        for (int i = 1; i < matrix.size(); i++) {
            ArrayNode currRow = (ArrayNode) matrix.get(i);
            if (currRow.size() != width) {
                throw SynapseException.invalidMatrix(location);
            }
        }

        // check elements are numbers
        for (int i = 0; i < matrix.size(); i++) {
            for (int j = 0; j < width; j++) {
                if (!matrix.get(i).get(j).isNumber()) {
                    throw SynapseException.invalidMatrix(location);
                }
            }
        }
    }
}
