package spl.synapse;

public enum Activation {
    RELU("relu"),
    SIGMOID("sigmoid"),
    SOFTMAX("softmax");

    private final String jsonName;

    // Initializes the enum constant with its corresponding JSON name
    Activation(String jsonName) {
        this.jsonName = jsonName;
    }

    // Returns the activation function name as used in JSON
    public String jsonName() {
        return jsonName;
    }

    // Maps a JSON activation name to the matching Activation constant, or returns
    // null if unknown
    public static Activation fromName(String s) {
        for (Activation a : values()) {
            if (a.jsonName.equals(s)) {
                return a;
            }
        }
        return null;
    }

    // Returns true for elementwise activations (RELU, SIGMOID) and false for
    // row-wise SOFTMAX
    public boolean isElementwise() {
        return this != SOFTMAX;
    }

// Activations are applied element by element, except softmax, which is applied to each row. Table 2
// also gives the derivative f'
// of each activation, which is needed for training; z is an element of Zℓ
// and a is the corresponding element of Aℓ

    // Computes the elementwise activation output for a single pre-activation value
    // z
    public double apply(double z) {
        switch (this) {
            case RELU:
                return z > 0.0 ? z : 0.0;
            case SIGMOID:
                if (z >= 0.0) {
                    double expNeg = StrictMath.exp(-z);
                    return 1.0 / (1.0 + expNeg);
                } else {
                    double expPos = StrictMath.exp(z);
                    return expPos / (1.0 + expPos);
                }
            case SOFTMAX:
                throw new UnsupportedOperationException("SOFTMAX is not elementwise; use softmaxRow");
            default:
                throw new IllegalStateException("Unknown activation: " + this);
        }
    }

    // Computes the activation derivative for backpropagation using z and/or output
    // a
    public double derivative(double z, double a) {
        switch (this) {
            case RELU:
                return z > 0.0 ? 1.0 : 0.0;
            case SIGMOID:
                return a * (1.0 - a);
            case SOFTMAX:
                throw new UnsupportedOperationException("SOFTMAX derivative is not elementwise");
            default:
                throw new IllegalStateException("Unknown activation: " + this);
        }
    }

    // Computes row-wise softmax probabilities from logits z and writes them into
    // out
    public static void softmaxRow(double[] z, double[] out) {
        if (z == null || out == null || z.length != out.length || z.length == 0) {
            throw new IllegalArgumentException("Invalid z or out array for softmaxRow");
        }

        double maxVal = Double.NEGATIVE_INFINITY;
        for (int i = 0; i < z.length; i++) {
            if (z[i] > maxVal) {
                maxVal = z[i];
            }
        }

        double sumExp = 0.0;
        for (int i = 0; i < z.length; i++) {
            double e = StrictMath.exp(z[i] - maxVal);
            out[i] = e;
            sumExp += e;
        }

        for (int i = 0; i < out.length; i++) {
            out[i] /= sumExp;
        }
    }
}
