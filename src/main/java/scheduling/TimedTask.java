package scheduling;

public interface TimedTask extends Runnable {
    void recordExecution(int workerId, long startNs, long endNs);
}
