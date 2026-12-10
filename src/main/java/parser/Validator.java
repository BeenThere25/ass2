package parser;

import java.nio.file.Path;

public final class Validator {

    Validator validator = new Validator();

    private Validator() {
        throw new UnsupportedOperationException("Not implemented");//TODO: singleton pattern, no instances
    }

    public static InputSpec validate(Path inputFile) throws SynapseException {
        throw new UnsupportedOperationException("Not implemented");//TODO: implement validation logic
    }
}
