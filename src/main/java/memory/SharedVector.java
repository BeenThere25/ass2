package memory;

import java.util.concurrent.atomic.AtomicLong;

// Replaces the manual reader/writer counters and monitor wait/notify calls with ReentrantReadWriteLock.
// Allows multiple worker threads to read concurrently while guaranteeing exclusive access for writers.
// Prevents IllegalMonitorStateException and broken interrupt handling during lock acquisition.
// Pairs naturally with try/finally unlocking and deterministic lock ordering by vector id to avoid deadlocks.
import java.util.concurrent.locks.ReentrantReadWriteLock;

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
    // Protects concurrent reads and exclusive writes per vector instance
    private final ReentrantReadWriteLock lock = new ReentrantReadWriteLock();
    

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

    // Acquires shared read access; blocks if a writer holds or requests the lock
    public void readLock() {
        lock.readLock().lock();
    }

    // Releases shared read access
    public void readUnlock() {
        lock.readLock().unlock();
    }

    // Acquires exclusive write access after active readers and writers finish
    public void writeLock() {
        lock.writeLock().lock();
    }

    // Releases exclusive write access
    public void writeUnlock() {
        lock.writeLock().unlock();
    }

    public double[] toArray() {
        double[] copy = new double[vector.length];
        readLock();
        try {
        for (int i = 0; i < vector.length; i++) {
            copy[i] = vector[i];
        }
        } finally {
            readUnlock();
        }
        return copy;
    }
   
}
