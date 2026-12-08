package memory;

import java.util.concurrent.atomic.AtomicLong;

public class SharedVector {
    private static final AtomicLong NEXT_ID = new AtomicLong();

    private final long id = NEXT_ID.getAndIncrement();
    private final double[] vector;

    public SharedVector(int length) {
        this.vector = new double[length];
    }

    public SharedVector(double[] values) {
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

    public void readLock() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void readUnlock() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void writeLock() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public void writeUnlock() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public double[] toArray() {
        throw new UnsupportedOperationException("Not implemented");
    }
}
