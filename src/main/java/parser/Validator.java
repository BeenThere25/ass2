package parser;

import java.nio.file.Path;
import java.util.ArrayList;

import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.node.ArrayNode;
import com.fasterxml.jackson.databind.node.ObjectNode;

import spl.synapse.Activation;

public final class Validator {

    private Validator() {
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        InputParser inputParser = new InputParser();
        JsonNode json = inputParser.parse(String.valueOf(inputFile));
        structureCheck(json);
        // check and init inputs
        checkMatrix(json.get("inputs"), "inputs");
        double[][] inputs = initMatrix(json.get("inputs"));

        // init mode
        Mode mode = Mode.fromJson(json.get("mode").asText());

        // check and init layers
        ArrayNode layersJson = (ArrayNode) json.get("layers");
        ArrayList<LayerSpec> layers = new ArrayList<>(layersJson.size());
        for (int i = 0; i < layersJson.size(); i++) {
            ObjectNode layerjson = (ObjectNode) layersJson.get(i);

            checkMatrix(layerjson.get("weights"), SynapseException.layerField(i, "weights"));
            checkMatrix(layerjson.get("bias"), SynapseException.layerField(i, "bias"));
            double[][] weights = initMatrix(layerjson.get("weights"));
            double[][] bias = initMatrix(layerjson.get("bias"));

            // check and init activation
            String activationString = layerjson.get("activation").asText();
            if (!(activationString.equals(Activation.RELU.jsonName())
                    || activationString.equals(Activation.SIGMOID.jsonName())
                    || activationString.equals(Activation.SOFTMAX.jsonName()))) {
                throw SynapseException.unknownActivation(i, activationString);
            }

            Activation activation = Activation.fromName(activationString);

            if (i < layersJson.size() - 1 && activation.equals(Activation.SOFTMAX)) {
                throw SynapseException.softmaxNotLast(i);
            }

            LayerSpec layer = new LayerSpec(weights, bias, activation);
            layers.add(layer);

            // check validty of dimentions
            int numOfRowsInWeights = layer.inputWidth();
            if (i == 0) {
                int inputsWidth = inputs[0].length;
                if (numOfRowsInWeights != inputsWidth) {
                    throw SynapseException.rowsMismatch(i, inputsWidth, numOfRowsInWeights);
                }
            } else {
                int prevWeightsWidth = layers.get(i - 1).outputWidth();
                if (numOfRowsInWeights != prevWeightsWidth) {
                    throw SynapseException.rowsMismatch(i, prevWeightsWidth, numOfRowsInWeights);
                }
            }

            // check bias
            ArrayNode biasJson = (ArrayNode) layerjson.get("bias");
            int biasWidth = biasJson.get(0).size();
            int weightsWidth = layers.get(i).outputWidth();
            if (biasJson.size() != 1 || biasWidth != weightsWidth) {
                throw SynapseException.biasMismatch(i, weightsWidth, biasJson.size(), biasWidth);
            }

        }

        // check and init training mode spedific parameters
        if (mode == Mode.TRAIN) {
            if (!layers.get(layers.size() - 1).getActivation()
                    .equals(Activation.SOFTMAX)) {
                throw SynapseException.trainRequiresSoftmax(layersJson.size() - 1);
            }

            JsonNode lrNode = json.get("learningRate");
            if (!lrNode.isNumber() || !Double.isFinite(lrNode.asDouble()) || lrNode.asDouble() <= 0) {
                throw SynapseException.badHyperParameter("learningRate");
            }

            double learningRate = lrNode.asDouble();

            int epochs = readPositiveInt(json, "epochs");
            int batchSize = readPositiveInt(json, "batchSize");

            int[] labels = initLabels(json);

            return InputSpec.forTraining(layers, inputs, labels, learningRate, epochs, batchSize);
        }

        return InputSpec.forInference(layers, inputs);
    }

    private static int readPositiveInt(JsonNode json, String field) throws SynapseException {
        JsonNode node = json.get(field);
        if (node == null || !node.isIntegralNumber() || !node.canConvertToInt()) {
            throw SynapseException.badHyperParameter(field);
        }
        int value = node.asInt();
        if (value < 1) {
            throw SynapseException.badHyperParameter(field);
        }
        return value;
    }

    private static int[] initLabels(JsonNode json) throws SynapseException {
        JsonNode labelsNode = json.get("labels");
        if (labelsNode == null || !labelsNode.isArray()) {
            throw SynapseException.labelsMismatch();
        }

        ArrayNode labelsJson = (ArrayNode) json.get("labels");
        ArrayNode layersJson = (ArrayNode) json.get("layers");
        if (labelsJson.size() != json.get("inputs").size()) {
            throw SynapseException.labelsMismatch();
        }

        int[] labels = new int[labelsJson.size()];

        for (int i = 0; i < labelsJson.size(); i++) {
            if (!labelsJson.get(i).isIntegralNumber()) {
                throw SynapseException.badLabel(i);
            }
            int label = labelsJson.get(i).asInt();
            if (label < 0 || label >= layersJson.get(layersJson.size() - 1).get("weights").get(0).size()) {
                throw SynapseException.badLabel(i);
            }

            labels[i] = label;
        }

        return labels;
    }

    private static void structureCheck(JsonNode json) throws SynapseException {
        if (!json.isObject()) {
            throw SynapseException.malformed();
        }

        if ((!json.hasNonNull("mode")) ||
                !json.get("mode").isTextual() ||
                !(json.get("mode").asText().equals(Mode.TRAIN.jsonName())
                        || json.get("mode").asText().equals(Mode.INFER.jsonName()))) {
            throw SynapseException.malformed();
        }

        if (!json.has("inputs")) {
            throw SynapseException.malformed();
        }

        if (!json.hasNonNull("layers")) {
            throw SynapseException.malformed();
        }

        JsonNode layers = json.get("layers");
        if (!layers.isArray() || layers.isEmpty()) {
            throw SynapseException.malformed();
        }

        for (int i = 0; i < layers.size(); i++) {
            JsonNode layer = layers.get(i);
            if (!layer.isObject() || !layer.has("weights") || !layer.has("bias")
                    || !layer.hasNonNull("activation") || !layer.get("activation").isTextual()) {
                throw SynapseException.malformed();
            }
            if (json.get("mode").asText().equals(Mode.TRAIN.jsonName()) &&
                    (!json.has("labels")
                            || !json.has("learningRate")
                            || !json.has("epochs")
                            || !json.has("batchSize"))) {
                throw SynapseException.malformed();
            }
        }
    }

    private static void checkMatrix(JsonNode matrix, String location) throws SynapseException {
        if (matrix.isNull() || !matrix.isArray()) {
            throw SynapseException.invalidMatrix(location);
        }

        if (matrix.isEmpty()) {
            throw SynapseException.invalidMatrix(location);
        }

        // check 2D array
        for (int i = 0; i < matrix.size(); i++) {
            JsonNode currRow = matrix.get(i);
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

    private static double[][] initMatrix(JsonNode matrix) {
        int width = matrix.get(0).size();
        double[][] ret = new double[matrix.size()][width];

        for (int i = 0; i < ret.length; i++) {
            for (int j = 0; j < width; j++) {
                ret[i][j] = matrix.get(i).get(j).asDouble();
            }
        }

        return ret;
    }
}
