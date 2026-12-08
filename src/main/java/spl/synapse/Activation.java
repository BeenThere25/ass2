package spl.synapse;

public enum Activation {
    RELU("relu"),
    SIGMOID("sigmoid"),
    SOFTMAX("softmax");

    private final String jsonName;

    Activation(String jsonName) {
        this.jsonName = jsonName;
    }

    public String jsonName() {
        return jsonName;
    }

    public static Activation fromName(String s) {
        for (Activation a : values()) {
            if (a.jsonName.equals(s)) {
                return a;
            }
        }
        return null;
    }

    public boolean isElementwise() {
        return this != SOFTMAX;
    }

    public double apply(double z) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public double derivative(double z, double a) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static void softmaxRow(double[] z, double[] out) {
        throw new UnsupportedOperationException("Not implemented");
    }
}
