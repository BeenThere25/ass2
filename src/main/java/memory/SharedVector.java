package memory;

import java.util.concurrent.atomic.AtomicLong;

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
public class SharedVector {
    private static final AtomicLong NEXT_ID = new AtomicLong();

    private final long id = NEXT_ID.getAndIncrement();
    private final double[] vector;
    private int readCount = 0;
    private int writeCount = 0;
    private int writeRequestCount = 0;
    

    public SharedVector(int length) {
        if (length <= 0) {
            throw new IllegalArgumentException("Length must be positive");
        }
        this.vector = new double[length];
    }

    public SharedVector(double[] values) {
        if (values == null || values.length == 0) {
            throw new IllegalArgumentException("Values array must not be null or empty");
        }
        this.vector = values.clone();
    }

    public long getId() {
        return id;
    }

    public int length() {
        return vector.length;
    }

    public double get(int index) {
        return vector[index];
    }

    public void set(int index, double value) {
        vector[index] = value;
    }

    public synchronized void readLock() {
        while (writeCount > 0 || writeRequestCount > 0) {
            try {
                wait();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        readCount++;
    }

    public synchronized void readUnlock() {
        readCount--;
            notifyAll();
        
    }

    public void writeLock() {
        writeRequestCount++;
        while (readCount > 0 || writeCount > 0) {
            try {
                wait();
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            }
        }
        writeRequestCount--;
        writeCount++;
    }

    public void writeUnlock() {
        writeCount--;
        notifyAll();

    }

    public double[] toArray() {
        double[] copy = new double[vector.length];
        for (int i = 0; i < vector.length; i++) {
            copy[i] = vector[i];
        }
        return copy;
    }
   
}
