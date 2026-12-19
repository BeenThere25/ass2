package spl.synapse.kernel;

import java.util.List;

public final class Partitioner {
    private Partitioner() {

    }

    public static int chunkSize(int units, int numThreads) {
        return Math.max(1, (int) Math.ceil((double) units / (2 * numThreads)));
    }

    // splits the units in a given batch
    public static List<KernelTask> split(int units, int numThreads, UnitRange body) {
        int chunkSize = chunkSize(units, numThreads);
        List<KernelTask> tasks = new java.util.ArrayList<>();
        int numOfTasks = (int) Math.ceil((double) units / chunkSize);
        for (int i = 0; i < numOfTasks; i++) {
            int first = i * chunkSize;
            int last = Math.min((numOfTasks + 1) * chunkSize, units) - 1;
            tasks.add(new KernelTask(i, first, last, body));
        }
        return tasks;
    }
}
