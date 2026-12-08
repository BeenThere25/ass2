package parser;

import java.math.BigDecimal;
import java.math.RoundingMode;

public final class NumberFormatter {
    private NumberFormatter() {
    }

    public static String format(double v) {
        BigDecimal rounded = BigDecimal.valueOf(v).setScale(6, RoundingMode.HALF_UP);
        if (rounded.signum() == 0) {
            return "0";
        }
        return rounded.stripTrailingZeros().toPlainString();
    }
}
