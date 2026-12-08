package parser;

public enum Mode {
    INFER("infer"),
    TRAIN("train");

    private final String jsonName;

    Mode(String jsonName) {
        this.jsonName = jsonName;
    }

    public String jsonName() {
        return jsonName;
    }

    public static Mode fromJson(String s) {
        for (Mode m : values()) {
            if (m.jsonName.equals(s)) {
                return m;
            }
        }
        return null;
    }
}
