package memory;
// Shared Tensors: SharedMatrix and SharedVector

// Every matrix of the network (X, each Wℓ
// , bℓ
// , Zℓ
// , Aℓ
// , Gℓ
// , dWℓ
// , dbℓ
// , the block sums and the losses)

// is a SharedMatrix, which manages its data as an array of SharedVector rows. A SharedVector
// wraps a double[] and a unique long id, taken from a global AtomicLong when the vector is created.
// Tasks that run at the same time on different workers read and write these vectors. How the vectors
// are protected is your decision: you may use locks, volatile fields or atomic variables (in these
// two classes you may use java.util.concurrent.locks and java.util.concurrent.atomic), or
// no synchronization at all where your design shows that none is needed. Whatever you choose must
// guarantee that no task reads a value while another task is writing it, and that the
// shared tensors can never cause a deadlock. The report asks you to explain your choice.

public class SharedMatrix {
    private final SharedVector[] vectors;

    public SharedMatrix(int rows, int cols) {
        this.vectors = new SharedVector[rows];
        for (int i = 0; i < rows; i++) {
            vectors[i] = new SharedVector(cols);
        }
    }

    public SharedMatrix(double[][] matrix) {
        this.vectors = new SharedVector[matrix.length];
        for (int i = 0; i < matrix[0].length; i++) {
            vectors[i] = new SharedVector(matrix[i]);
        }
    }

    public SharedMatrix(SharedVector[] rows) {
        this.vectors = rows.clone(); // TODO: should this be copy or just assignment?
    }

    public SharedVector get(int index) {

        return vectors[index];

    }

    public int length() {
        if (vectors == null)
            return 0;
        return vectors.length;
    }

    public int cols() {
        if (vectors == null || vectors.length == 0 || vectors[0] == null) {
            return 0;
        }
        return vectors[0].length();
    }

    public SharedMatrix view(int from, int to) {
        if (from < 0 || to > vectors.length || from >= to) {
            throw new IllegalArgumentException("Invalid view range");
        }
        SharedVector[] viewVectors = new SharedVector[to - from];
        for (int i = from; i < to; i++) {
            viewVectors[i - from] = vectors[i];
        }
        return new SharedMatrix(viewVectors);
    }

    // chack if need th lock and if this is what the func do
    public double[][] readRowMajor() {
        double[][] result = new double[length()][cols()];
        for (int i = 0; i < vectors.length; i++) {
            SharedVector row = vectors[i];
            row.readLock();
            try {
                result[i] = row.toArray();
            } finally {
                row.readUnlock();
            }
        }
        return result;
    }
}
