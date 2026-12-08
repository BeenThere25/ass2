package spl.synapse.kernel;

public enum KernelType {
    LINEAR("LINEAR"),
    ACTIVATE("ACTIVATE"),
    LOSS("LOSS"),
    OUTGRAD("OUTGRAD"),
    WGRAD("WGRAD"),
    BGRAD_PARTIAL("BGRAD-PARTIAL"),
    BGRAD_COMBINE("BGRAD-COMBINE"),
    BACKPROP("BACKPROP"),
    UPDATE("UPDATE"),
    LOSS_PARTIAL("LOSS-PARTIAL"),
    LOSS_COMBINE("LOSS-COMBINE");

    private final String logName;

    KernelType(String logName) {
        this.logName = logName;
    }

    public String logName() {
        return logName;
    }
}
