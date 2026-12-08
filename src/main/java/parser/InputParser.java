package parser;

import com.fasterxml.jackson.databind.DeserializationFeature;
import com.fasterxml.jackson.databind.JsonNode;
import com.fasterxml.jackson.databind.ObjectMapper;
import com.fasterxml.jackson.databind.json.JsonMapper;

import java.io.File;
import java.io.IOException;

public class InputParser {
    private static final ObjectMapper MAPPER = JsonMapper.builder()
            .enable(DeserializationFeature.FAIL_ON_TRAILING_TOKENS)
            .build();

    public JsonNode parse(String inputPath) throws SynapseException {
        try {
            JsonNode root = MAPPER.readTree(new File(inputPath));
            if (root == null || root.isMissingNode()) {
                throw SynapseException.malformed();
            }
            return root;
        } catch (IOException e) {
            throw SynapseException.malformed();
        }
    }
}
