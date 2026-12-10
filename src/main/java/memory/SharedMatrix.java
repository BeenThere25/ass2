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
