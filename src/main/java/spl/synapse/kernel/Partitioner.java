package spl.synapse.kernel;

import java.util.List;

public final class Partitioner {
    private Partitioner() {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static int chunkSize(int units, int numThreads) {
        throw new UnsupportedOperationException("Not implemented");
    }

    public static List<KernelTask> split(int units, int numThreads, UnitRange body) {
        throw new UnsupportedOperationException("Not implemented");
    }
}
