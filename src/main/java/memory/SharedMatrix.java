package memory;

public class SharedMatrix {
    private final SharedVector[] vectors;

    public SharedMatrix(int rows, int cols) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedMatrix(double[][] matrix) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedMatrix(SharedVector[] rows) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedVector get(int index) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public int length() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public int cols() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public SharedMatrix view(int from, int to) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public double[][] readRowMajor() {
        throw new UnsupportedOperationException("Not implemented");
    }
}
