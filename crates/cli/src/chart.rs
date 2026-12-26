//! Draws recall against queries per second as an SVG for the README.

use std::fmt::Write;

const WIDTH: f64 = 720.0;
const HEIGHT: f64 = 440.0;
const LEFT: f64 = 72.0;
const RIGHT: f64 = 24.0;
const TOP: f64 = 84.0;
const BOTTOM: f64 = 56.0;

const COLORS: [&str; 2] = ["#257de0", "#f47230"];
const INK: &str = "#191919";
const SOFT_INK: &str = "#666666";
const GRID: &str = "#e6e6e6";

pub struct Series {
    pub name: &'static str,
    /// Recall and queries per second.
    pub points: Vec<(f64, f64)>,
}

/// Recall is on a linear axis and speed on a logarithmic one.
pub fn draw(series: &[Series]) -> String {
    let points = || series.iter().flat_map(|s| &s.points);
    let min_recall = points().map(|p| p.0).fold(1.0, f64::min);
    // Start at a multiple of 0.05, below every point.
    let x_min = ((min_recall * 20.0).floor() / 20.0).min(0.95);
    let min_power = points().map(|p| p.1).fold(f64::MAX, f64::min).log10();
    let max_power = points().map(|p| p.1).fold(1.0, f64::max).log10();
    let (y_min, y_max) = (
        min_power.floor(),
        max_power.ceil().max(min_power.floor() + 1.0),
    );

    let x = |recall: f64| LEFT + (recall - x_min) / (1.0 - x_min) * (WIDTH - LEFT - RIGHT);
    let y = |qps: f64| {
        let share = (qps.log10() - y_min) / (y_max - y_min);
        HEIGHT - BOTTOM - share * (HEIGHT - TOP - BOTTOM)
    };

    let mut svg = String::new();
    let mut line = |text: String| writeln!(svg, "{text}").expect("a String takes any text");
    line(format!(
        r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" font-family="system-ui, sans-serif" font-size="13" role="img" aria-label="Recall against queries per second">"#
    ));
    line(r##"<rect width="100%" height="100%" fill="#ffffff"/>"##.into());
    line(format!(
        r#"<text x="{LEFT}" y="28" font-size="16" font-weight="600" fill="{INK}">Recall@10 against queries per second on SIFT1M</text>"#
    ));

    let mut legend_x = LEFT;
    for (series, color) in series.iter().zip(COLORS) {
        line(format!(
            r#"<circle cx="{}" cy="50" r="5" fill="{color}"/><text x="{}" y="54.5" fill="{INK}">{}</text>"#,
            legend_x + 5.0,
            legend_x + 16.0,
            series.name
        ));
        legend_x += 40.0 + 8.0 * series.name.len() as f64;
    }

    let right = WIDTH - RIGHT;
    for power in y_min as i32..=y_max as i32 {
        let qps = 10f64.powi(power);
        let y = y(qps);
        line(format!(
            r#"<line x1="{LEFT}" y1="{y:.1}" x2="{right}" y2="{y:.1}" stroke="{GRID}"/><text x="{}" y="{:.1}" text-anchor="end" fill="{SOFT_INK}">{}</text>"#,
            LEFT - 10.0,
            y + 4.5,
            thousands(qps as u64)
        ));
    }
    let ticks = ((1.0 - x_min) * 20.0).round() as i32;
    for tick in 0..=ticks {
        let recall = x_min + f64::from(tick) / 20.0;
        line(format!(
            r#"<text x="{:.1}" y="{}" text-anchor="middle" fill="{SOFT_INK}">{recall:.2}</text>"#,
            x(recall),
            HEIGHT - BOTTOM + 20.0
        ));
    }
    line(format!(
        r#"<text x="{:.1}" y="{}" text-anchor="middle" fill="{SOFT_INK}">Recall@10</text>"#,
        (LEFT + right) / 2.0,
        HEIGHT - 12.0
    ));
    line(format!(
        r#"<text x="{LEFT}" y="{}" fill="{SOFT_INK}">Queries per second, one thread</text>"#,
        TOP - 8.0
    ));

    for (series, color) in series.iter().zip(COLORS) {
        let at: Vec<(f64, f64)> = series.points.iter().map(|p| (x(p.0), y(p.1))).collect();
        let path: Vec<String> = at.iter().map(|(x, y)| format!("{x:.1},{y:.1}")).collect();
        line(format!(
            r#"<polyline points="{}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>"#,
            path.join(" ")
        ));
        for (x, y) in at {
            line(format!(
                r##"<circle cx="{x:.1}" cy="{y:.1}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="2"/>"##
            ));
        }
    }
    line("</svg>".into());
    svg
}

/// Formats 12345 as `12,345`.
fn thousands(n: u64) -> String {
    let digits = n.to_string();
    let mut text = String::new();
    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            text.push(',');
        }
        text.push(digit);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draws_every_point_of_every_series() {
        let svg = draw(&[
            Series {
                name: "ours",
                points: vec![(0.8, 9_000.0), (0.95, 2_000.0)],
            },
            Series {
                name: "theirs",
                points: vec![(0.85, 9_500.0)],
            },
        ]);
        // One legend dot per series as well.
        assert_eq!(svg.matches("<circle").count(), 3 + 2);
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(!svg.contains("NaN") && !svg.contains("inf"));
    }

    #[test]
    fn groups_digits_in_thousands() {
        assert_eq!(thousands(100), "100");
        assert_eq!(thousands(1_000), "1,000");
        assert_eq!(thousands(1_234_567), "1,234,567");
    }
}
