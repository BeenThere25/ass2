package parser;

import java.nio.file.Path;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import spl.synapse.Activation;

public final class Validator {

    Validator validator = new Validator();

    private Validator() {
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        InputParser inputParser = new InputParser();
        JsonNode json = inputParser.parse(String.valueOf(inputFile));
        structureCheck(json);
        checkMatrix(json.get("inputs"), "inputs");
        Mode mode = Mode.fromJson(json.get("mode").asText());
        ArrayNode layers = (ArrayNode) json.get("layers");
        for (int i = 0; i < layers.size(); i++) {
            ObjectNode layer = (ObjectNode) layers.get(i);

            checkMatrix(layer.get("weights"), "layers[" + i + "]");
            checkMatrix(layer.get("bias"), "layers[" + i + "]");

            String activationString = layer.get("activation").asText();
            if (!(activationString.equals(Activation.RELU.jsonName())
                    || activationString.equals(Activation.SIGMOID.jsonName())
                    || activationString.equals(Activation.SOFTMAX.jsonName()))) {
                throw SynapseException.unknownActivation(i, activationString);
            }

            if (i < layers.size() - 1 && activationString.equals(Activation.SOFTMAX.jsonName())) {
                throw SynapseException.softmaxNotLast(i);
            }

            int numOfRowsInWeights = layer.get("weights").size();
            if (i == 0) {
                int inputsWidth = json.get("inputs").get(0).size();
                if (numOfRowsInWeights != inputsWidth) {
                    throw SynapseException.rowsMismatch(i, inputsWidth, numOfRowsInWeights);
                }
            } else {
                int prevWeightsWidth = layers.get(i - 1).get(0).size();
                if (numOfRowsInWeights != prevWeightsWidth) {
                    throw SynapseException.rowsMismatch(i, prevWeightsWidth, numOfRowsInWeights);
                }
            }
            ArrayNode bias = (ArrayNode) layer.get("bias");
            int biasWidth = bias.get(0).size();
            int weightsWidth = layer.get("weights").get(0).size();
            if (bias.size() != 1 || biasWidth != weightsWidth) {
                throw SynapseException.biasMismatch(i, weightsWidth, bias.size(), biasWidth);
            }
        }

        if (mode == Mode.TRAIN) {
            if (!layers.get(layers.size() - 1).get("activation").asText().equals(Activation.SOFTMAX)) {
                throw SynapseException.trainRequiresSoftmax(layers.size() - 1);
            }
            if (!(json.get("learningRate").isNumber() || json.get("learningRate").asDouble() <= 0)) {
                throw SynapseException.badHyperParameter("learningRate");
            }
            if (!(json.get("epochs").isIntegralNumber() || json.get("epochs").asInt() < 1)) {
                throw SynapseException.badHyperParameter("epochs");
            }
            if (!(json.get("batchSize").isIntegralNumber() || json.get("batchSize").asInt() < 1)) {
                throw SynapseException.badHyperParameter("batchSize");
            }
            ArrayNode labels = (ArrayNode) json.get("labels");
            if (labels.size() != json.get("inputs").size()) {
                throw SynapseException.labelsMismatch();
            }
            for (int i = 0; i < labels.size(); i++) {
                if (!labels.get(i).isIntegralNumber()) {
                    throw SynapseException.badLabel(i);
                }
                int label = labels.get(i).asInt();
                if (label < 0 || label >= layers.get(layers.size() - 1).get("weights").get(0).size()) {
                    throw SynapseException.badLabel(i);
                }
            }
        }

        return null;
    }

    private static void structureCheck(JsonNode json) throws SynapseException {
        if (!json.isObject()) {
            throw SynapseException.malformed();
        }

        if ((!json.hasNonNull("mode")) ||
                !(json.get("mode").isTextual() ||
                        !(json.get("mode").asText().equals(Mode.TRAIN.jsonName())
                                || json.get("mode").asText().equals(Mode.INFER.jsonName())))) {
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
