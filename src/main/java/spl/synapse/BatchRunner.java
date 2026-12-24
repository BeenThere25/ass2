package spl.synapse;

import java.util.ArrayList;
import java.util.List;

import parser.SchedulingLog;
import parser.SynapseException;
import scheduling.TiredExecutor;
import spl.synapse.kernel.KernelTask;
import spl.synapse.kernel.KernelType;
import spl.synapse.kernel.Partitioner;
import spl.synapse.kernel.UnitRange;

public final class BatchRunner {
    private final TiredExecutor executor;
    private final int numThreads;
    private final SchedulingLog log;
    private int epoch;
    private int step;
    private int batch;

    public BatchRunner(TiredExecutor executor, int numThreads, SchedulingLog log) {
        this.executor = executor;
        this.numThreads = numThreads;
        this.log = log;
        epoch = 0;
        step = 0;
        batch = 0;
    }

    public void setPosition(int epoch, int step) {
        this.epoch = epoch;
        this.step = step;
    }

    public void run(KernelType kernel, String target, int units, UnitRange body)
            throws SynapseException, InterruptedException {
        List<KernelTask> tasks = new ArrayList<>(
                Partitioner.split(units, numThreads, body));
        //makes it runnable for submitting to executor
        List<Runnable> runnableTasks = new ArrayList<>(tasks);
        batch++;
        try{
        executor.submitAll(runnableTasks);
        } catch (InterruptedException e) {
            throw SynapseException.nonFinite(target);
        }
        finally{
            log.tasks(batch, epoch, step, kernel, target, tasks);
        }

       // List<KernelTask> completedTasks = new ArrayList<>(runnableTasks);
        
    }
}
