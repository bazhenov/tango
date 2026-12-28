//! Renders CSV sample dumps to SVG plots.
//!
//! Each plot consists of an execution time plot on the left and a base vs. candidate
//! scatter plot (log-log scale) on the right.

use anyhow::{bail, Context, Result};
use std::{fmt::Write as _, fs, path::Path};

const WIDTH: f64 = 1000.;
const HEIGHT: f64 = 400.;
const FONT_SIZE: f64 = 12.;
const TICK_LEN: f64 = 9.;
const MINOR_TICK_LEN: f64 = 4.5;
/// Fraction of the data range added on both sides of an axis
const AXIS_MARGIN: f64 = 0.1;

const DARK_RED: &str = "#8b0000";
const DARK_GREEN: &str = "#006400";
const NAVY: &str = "#000080";
const RED: &str = "#ff0000";

/// Reads CSV dump (as written by `--dump`) and renders it to an SVG file
pub(crate) fn render_csv(input: &Path, output: &Path) -> Result<()> {
    let samples = read_csv(input)?;
    if samples.is_empty() {
        bail!("No samples found in {}", input.display());
    }

    let svg = render(&samples);
    fs::write(output, svg).with_context(|| format!("Unable to write {}", output.display()))?;
    Ok(())
}

/// Single observation: time per iteration (in nanoseconds) of baseline and candidate functions
#[derive(Clone, Copy)]
struct Sample {
    base: f64,
    candidate: f64,
}

/// Reads CSV file in a format `base_ns,candidate_ns,iterations`
fn read_csv(path: &Path) -> Result<Vec<Sample>> {
    let content =
        fs::read_to_string(path).with_context(|| format!("Unable to read {}", path.display()))?;
    let mut samples = vec![];
    for (no, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let parse = |s: &str| {
            s.trim()
                .parse::<f64>()
                .with_context(|| format!("Invalid number at line {}: {}", no + 1, s))
        };
        let fields = line.split(',').collect::<Vec<_>>();
        let [base, candidate, iterations] = fields.as_slice() else {
            bail!("Expected 3 columns at line {}", no + 1);
        };
        let iterations = parse(iterations)?;
        samples.push(Sample {
            base: parse(base)? / iterations,
            candidate: parse(candidate)? / iterations,
        });
    }
    Ok(samples)
}

#[derive(Clone, Copy)]
enum TimeUnit {
    Ns,
    Us,
    Ms,
    S,
}

impl TimeUnit {
    /// Chooses the largest unit in which a median sample is still at least 1
    fn select(samples: &[Sample]) -> Self {
        let mut values = samples
            .iter()
            .flat_map(|s| [s.base, s.candidate])
            .filter(|v| v.is_finite())
            .collect::<Vec<_>>();
        values.sort_by(f64::total_cmp);
        let median = values.get(values.len() / 2).copied().unwrap_or(0.);
        [Self::S, Self::Ms, Self::Us]
            .into_iter()
            .find(|unit| median >= unit.nanos())
            .unwrap_or(Self::Ns)
    }

    /// Number of nanoseconds in one unit
    fn nanos(self) -> f64 {
        match self {
            Self::Ns => 1.,
            Self::Us => 1e3,
            Self::Ms => 1e6,
            Self::S => 1e9,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Ns => "ns",
            Self::Us => "us",
            Self::Ms => "ms",
            Self::S => "s",
        }
    }

    fn scale(self, samples: &[Sample]) -> Vec<Sample> {
        samples
            .iter()
            .map(|s| Sample {
                base: s.base / self.nanos(),
                candidate: s.candidate / self.nanos(),
            })
            .collect()
    }
}

/// Builds both plots and renders them into a single SVG document
fn render(samples: &[Sample]) -> String {
    let unit = TimeUnit::select(samples);
    let samples = &unit.scale(samples);
    let mut svg = Svg::new(WIDTH, HEIGHT);

    let time_area = Rect::new(0., 0., WIDTH * 0.6, HEIGHT);
    time_plot(samples, unit).render(&mut svg, time_area, "time-plot");

    let scatter_area = Rect::new(WIDTH * 0.6, 0., WIDTH * 0.4, HEIGHT);
    scatter_plot(samples, unit).render(&mut svg, scatter_area, "scatter-plot");

    svg.finish()
}

fn time_plot(samples: &[Sample], unit: TimeUnit) -> Plot {
    let indexed = |f: fn(&Sample) -> f64| {
        samples
            .iter()
            .enumerate()
            .map(|(i, s)| (i as f64, f(s)))
            .collect::<Vec<_>>()
    };
    let series = vec![
        Series {
            title: Some("base".into()),
            points: indexed(|s| s.base),
            style: Style::line_points(DARK_RED, 0.2, 0.3),
        },
        Series {
            title: Some("-candidate".into()),
            points: indexed(|s| -s.candidate),
            style: Style::line_points(DARK_GREEN, 0.2, 0.3),
        },
        Series {
            title: Some("(candidate-baseline)".into()),
            points: indexed(|s| s.candidate - s.base),
            style: Style::line(NAVY, 0.5),
        },
    ];
    let x = Axis::fit(Scale::Linear, series.iter().flat_map(|s| s.xs()));
    let y = Axis::fit(Scale::Linear, series.iter().flat_map(|s| s.ys()));
    Plot {
        title: Some("Execution time".into()),
        x_label: "observation no".into(),
        y_label: format!("time ({}.)", unit.name()),
        x,
        y,
        series,
        show_key: true,
        vertical_x_ticks: false,
    }
}

fn scatter_plot(samples: &[Sample], unit: TimeUnit) -> Plot {
    let points = samples
        .iter()
        .map(|s| (s.base, s.candidate))
        .collect::<Vec<_>>();
    // Both axes share the same range, so f(x) = x is a diagonal of the plot
    let all_values = || points.iter().flat_map(|p| [p.0, p.1]);
    let x = Axis::fit(Scale::Log, all_values());
    let y = Axis::fit(Scale::Log, all_values());
    let diagonal = Series {
        title: None,
        points: vec![(x.min, x.min), (x.max, x.max)],
        style: Style::line(RED, 1.).dashed("6,3,2,3,2,3"),
    };
    let scatter = Series {
        title: Some("time to execute".into()),
        points,
        style: Style::points(DARK_GREEN, 0.5),
    };
    Plot {
        title: None,
        x_label: format!("time ({}.) - base", unit.name()),
        y_label: format!("time ({}.) - candidate", unit.name()),
        x,
        y,
        series: vec![diagonal, scatter],
        show_key: false,
        vertical_x_ticks: true,
    }
}

#[derive(Clone, Copy)]
struct Rect {
    x: f64,
    y: f64,
    width: f64,
    height: f64,
}

impl Rect {
    fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    fn right(&self) -> f64 {
        self.x + self.width
    }

    fn bottom(&self) -> f64 {
        self.y + self.height
    }

    fn shrink(&self, left: f64, top: f64, right: f64, bottom: f64) -> Self {
        Self::new(
            self.x + left,
            self.y + top,
            self.width - left - right,
            self.height - top - bottom,
        )
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Scale {
    Linear,
    Log,
}

struct Tick {
    value: f64,
    label: Option<String>,
}

/// Axis range with a scale. Range covers the data with a margin on both sides.
struct Axis {
    min: f64,
    max: f64,
    scale: Scale,
}

impl Axis {
    /// Creates an axis covering all given values. Non-positive values are ignored on log scale.
    fn fit(scale: Scale, values: impl IntoIterator<Item = f64>) -> Self {
        let (min, max) = values
            .into_iter()
            .filter(|v| v.is_finite() && (scale == Scale::Linear || *v > 0.))
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
                (lo.min(v), hi.max(v))
            });
        let (min, max) = if min > max { (1., 10.) } else { (min, max) };

        match scale {
            Scale::Linear => {
                let span = max - min;
                let margin = if span > 0. {
                    span * AXIS_MARGIN
                } else if min != 0. {
                    min.abs() * AXIS_MARGIN
                } else {
                    1.
                };
                Self {
                    min: min - margin,
                    max: max + margin,
                    scale,
                }
            }
            Scale::Log => {
                // Margin is applied in log space, so it looks the same on both sides of the plot
                let (lo, hi) = (min.log10(), max.log10());
                let span = hi - lo;
                let margin = if span > 0. { span * AXIS_MARGIN } else { 0.05 };
                Self {
                    min: 10f64.powf(lo - margin),
                    max: 10f64.powf(hi + margin),
                    scale,
                }
            }
        }
    }

    /// Maps value to the `[0; 1]` range relative to the axis boundaries
    fn normalize(&self, value: f64) -> f64 {
        match self.scale {
            Scale::Linear => (value - self.min) / (self.max - self.min),
            Scale::Log => {
                (value.log10() - self.min.log10()) / (self.max.log10() - self.min.log10())
            }
        }
    }

    fn ticks(&self) -> Vec<Tick> {
        match self.scale {
            Scale::Linear => linear_ticks(self.min, self.max),
            Scale::Log => {
                let decades = (self.max / self.min).log10();
                // Less than a decade has too few 1..9 x 10^k ticks, so linear ticks are used instead
                if decades < 1. {
                    return linear_ticks(self.min, self.max);
                }
                // On a narrow range every intermediate tick is labeled, otherwise only decades are
                let label_all = decades <= 2.;
                let lo = self.min.log10().floor() as i32;
                let hi = self.max.log10().ceil() as i32;
                let mut ticks = vec![];
                for exp in lo..=hi {
                    for m in 1..=9 {
                        let value = m as f64 * 10f64.powi(exp);
                        if value < self.min || value > self.max {
                            continue;
                        }
                        let label = (m == 1 || label_all).then(|| format_log_label(m, exp));
                        ticks.push(Tick { value, label });
                    }
                }
                ticks
            }
        }
    }
}

/// All labeled multiples of a "nice" step within a given range
fn linear_ticks(min: f64, max: f64) -> Vec<Tick> {
    let step = linear_step(max - min);
    let decimals = (-step.log10().floor()).max(0.) as usize;
    let first = (min / step).ceil() as i64;
    let last = (max / step).floor() as i64;
    (first..=last)
        .map(|i| i as f64 * step)
        .map(|value| Tick {
            value,
            label: Some(format_number(value, decimals)),
        })
        .collect()
}

/// Chooses "nice" step (1, 2 or 5 times power of 10) giving 5-10 ticks for a given range
fn linear_step(range: f64) -> f64 {
    let raw = range / 8.;
    let magnitude = 10f64.powf(raw.log10().floor());
    let normalized = raw / magnitude;
    let nice = if normalized <= 1. {
        1.
    } else if normalized <= 2. {
        2.
    } else if normalized <= 5. {
        5.
    } else {
        10.
    };
    nice * magnitude
}

fn format_number(value: f64, decimals: usize) -> String {
    let s = format!("{:.*}", decimals, value);
    // Strip trailing zeros (gnuplot "%g" style) and avoid "-0" labels
    let s = if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    } else {
        s
    };
    if s.trim_start_matches('-')
        .chars()
        .all(|c| c == '0' || c == '.')
    {
        s.trim_start_matches('-').to_string()
    } else {
        s
    }
}

fn format_log_label(mantissa: u32, exp: i32) -> String {
    if (-5..=6).contains(&exp) {
        format_number(mantissa as f64 * 10f64.powi(exp), (-exp).max(0) as usize)
    } else {
        format!("{mantissa}e{exp}")
    }
}

#[derive(Clone)]
struct Style {
    color: &'static str,
    line_width: Option<f64>,
    point_size: Option<f64>,
    dash: Option<&'static str>,
}

impl Style {
    fn line(color: &'static str, width: f64) -> Self {
        Self {
            color,
            line_width: Some(width),
            point_size: None,
            dash: None,
        }
    }

    fn points(color: &'static str, size: f64) -> Self {
        Self {
            color,
            line_width: None,
            point_size: Some(size),
            dash: None,
        }
    }

    fn line_points(color: &'static str, width: f64, size: f64) -> Self {
        Self {
            point_size: Some(size),
            ..Self::line(color, width)
        }
    }

    fn dashed(self, dash: &'static str) -> Self {
        Self {
            dash: Some(dash),
            ..self
        }
    }
}

struct Series {
    title: Option<String>,
    points: Vec<(f64, f64)>,
    style: Style,
}

impl Series {
    fn xs(&self) -> impl Iterator<Item = f64> + '_ {
        self.points.iter().map(|p| p.0)
    }

    fn ys(&self) -> impl Iterator<Item = f64> + '_ {
        self.points.iter().map(|p| p.1)
    }
}

struct Plot {
    title: Option<String>,
    x_label: String,
    y_label: String,
    x: Axis,
    y: Axis,
    series: Vec<Series>,
    show_key: bool,
    /// Render X axis tick labels vertically (for dense labels that do not fit horizontally)
    vertical_x_ticks: bool,
}

impl Plot {
    /// Renders plot into a given area of the canvas. `id` is used to make SVG ids unique.
    fn render(&self, svg: &mut Svg, area: Rect, id: &str) {
        let top = if self.title.is_some() { 54. } else { 18. };
        let frame = area.shrink(72.5, top, 25., self.bottom_margin());

        self.render_grid_and_ticks(svg, frame);
        self.render_series(svg, frame, id);
        svg.rect(frame, "black", 1.);
        self.render_labels(svg, area, frame);
        if self.show_key {
            self.render_key(svg, frame);
        }
    }

    /// Bottom margin must fit X axis tick labels and the axis label
    fn bottom_margin(&self) -> f64 {
        if !self.vertical_x_ticks {
            return 57.6;
        }
        let max_len = (self.x.ticks().iter())
            .filter_map(|t| t.label.as_ref())
            .map(|l| l.chars().count())
            .max()
            .unwrap_or(0);
        // Approximate label width using average glyph width of Arial
        57.6f64.max(8. + max_len as f64 * FONT_SIZE * 0.6 + 24.)
    }

    fn to_screen(&self, frame: Rect, (x, y): (f64, f64)) -> (f64, f64) {
        (
            frame.x + self.x.normalize(x) * frame.width,
            frame.bottom() - self.y.normalize(y) * frame.height,
        )
    }

    fn render_grid_and_ticks(&self, svg: &mut Svg, frame: Rect) {
        for tick in self.x.ticks() {
            let x = frame.x + self.x.normalize(tick.value) * frame.width;
            let len = if tick.label.is_some() {
                TICK_LEN
            } else {
                MINOR_TICK_LEN
            };
            if let Some(label) = &tick.label {
                svg.grid_line((x, frame.y), (x, frame.bottom()));
                if self.vertical_x_ticks {
                    svg.text(x + 4., frame.bottom() + 8., label, Anchor::End, -90.);
                } else {
                    svg.text(x, frame.bottom() + 18., label, Anchor::Middle, 0.);
                }
            }
            svg.line((x, frame.bottom()), (x, frame.bottom() - len), "black", 1.);
            svg.line((x, frame.y), (x, frame.y + len), "black", 1.);
        }
        for tick in self.y.ticks() {
            let y = frame.bottom() - self.y.normalize(tick.value) * frame.height;
            let len = if tick.label.is_some() {
                TICK_LEN
            } else {
                MINOR_TICK_LEN
            };
            if let Some(label) = &tick.label {
                svg.grid_line((frame.x, y), (frame.right(), y));
                svg.text(frame.x - 8., y + 4., label, Anchor::End, 0.);
            }
            svg.line((frame.x, y), (frame.x + len, y), "black", 1.);
            svg.line((frame.right(), y), (frame.right() - len, y), "black", 1.);
        }
    }

    fn render_series(&self, svg: &mut Svg, frame: Rect, id: &str) {
        let clip_id = format!("{id}-clip");
        svg.begin_clip(&clip_id, frame);
        for series in &self.series {
            let points = series
                .points
                .iter()
                .filter(|(x, y)| {
                    let valid = |v: &f64, axis: &Axis| axis.scale == Scale::Linear || *v > 0.;
                    valid(x, &self.x) && valid(y, &self.y)
                })
                .map(|p| self.to_screen(frame, *p))
                .collect::<Vec<_>>();
            if let Some(width) = series.style.line_width {
                svg.polyline(&points, series.style.color, width, series.style.dash);
            }
            if let Some(size) = series.style.point_size {
                svg.points(&points, series.style.color, size);
            }
        }
        svg.end_clip();
    }

    fn render_labels(&self, svg: &mut Svg, area: Rect, frame: Rect) {
        let center_x = frame.x + frame.width / 2.;
        let center_y = frame.y + frame.height / 2.;
        if let Some(title) = &self.title {
            svg.text(center_x, area.y + 31., title, Anchor::Middle, 0.);
        }
        svg.text(
            center_x,
            area.bottom() - 9.,
            &self.x_label,
            Anchor::Middle,
            0.,
        );
        svg.text(area.x + 19., center_y, &self.y_label, Anchor::Middle, -90.);
    }

    /// Renders legend in the top right corner of the plot (gnuplot default key placement)
    fn render_key(&self, svg: &mut Svg, frame: Rect) {
        let sample_end = frame.right() - 12.;
        let sample_start = sample_end - 40.;
        let entries = self
            .series
            .iter()
            .filter_map(|s| Some((s.title.as_ref()?, s)));
        for (i, (title, series)) in entries.enumerate() {
            let y = frame.y + 18. + i as f64 * 16.;
            svg.text(sample_start - 8., y + 4., title, Anchor::End, 0.);
            let sample = [(sample_start, y), (sample_end, y)];
            if let Some(width) = series.style.line_width {
                svg.polyline(&sample, series.style.color, width, series.style.dash);
            }
            if let Some(size) = series.style.point_size {
                svg.points(&sample, series.style.color, size);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Anchor {
    Middle,
    End,
}

/// Minimal SVG document builder
struct Svg {
    buf: String,
}

impl Svg {
    fn new(width: f64, height: f64) -> Self {
        let mut buf = String::new();
        writeln!(
            buf,
            r##"<?xml version="1.0" encoding="utf-8" standalone="no"?>
<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">
<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>"##
        )
        .unwrap();
        Self { buf }
    }

    fn finish(mut self) -> String {
        self.buf.push_str("</svg>\n");
        self.buf
    }

    fn line(&mut self, (x1, y1): (f64, f64), (x2, y2): (f64, f64), color: &str, width: f64) {
        writeln!(
            self.buf,
            r#"<path d="M{x1:.2},{y1:.2} L{x2:.2},{y2:.2}" stroke="{color}" stroke-width="{width}"/>"#
        )
        .unwrap();
    }

    fn grid_line(&mut self, (x1, y1): (f64, f64), (x2, y2): (f64, f64)) {
        writeln!(
            self.buf,
            r#"<path d="M{x1:.2},{y1:.2} L{x2:.2},{y2:.2}" stroke="gray" stroke-width="0.75" stroke-dasharray="2,4"/>"#
        )
        .unwrap();
    }

    fn rect(&mut self, r: Rect, color: &str, width: f64) {
        writeln!(
            self.buf,
            r#"<rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}" fill="none" stroke="{color}" stroke-width="{width}"/>"#,
            r.x, r.y, r.width, r.height
        )
        .unwrap();
    }

    fn polyline(&mut self, points: &[(f64, f64)], color: &str, width: f64, dash: Option<&str>) {
        if points.len() < 2 {
            return;
        }
        let mut d = String::new();
        for (i, (x, y)) in points.iter().enumerate() {
            let cmd = if i == 0 { 'M' } else { 'L' };
            write!(d, "{cmd}{x:.2},{y:.2} ").unwrap();
        }
        let dash = dash
            .map(|d| format!(r#" stroke-dasharray="{d}""#))
            .unwrap_or_default();
        writeln!(
            self.buf,
            r#"<path d="{}" fill="none" stroke="{color}" stroke-width="{width}"{dash}/>"#,
            d.trim_end()
        )
        .unwrap();
    }

    /// Draws "+" shaped markers (gnuplot point type 1). `size` is a gnuplot point size multiplier.
    fn points(&mut self, points: &[(f64, f64)], color: &str, size: f64) {
        if points.is_empty() {
            return;
        }
        let half = 4.5 * size;
        let mut d = String::new();
        for (x, y) in points {
            write!(
                d,
                "M{:.2},{y:.2} h{:.2} M{x:.2},{:.2} v{:.2} ",
                x - half,
                2. * half,
                y - half,
                2. * half
            )
            .unwrap();
        }
        writeln!(
            self.buf,
            r#"<path d="{}" fill="none" stroke="{color}" stroke-width="0.5"/>"#,
            d.trim_end()
        )
        .unwrap();
    }

    fn text(&mut self, x: f64, y: f64, text: &str, anchor: Anchor, rotate: f64) {
        let anchor = match anchor {
            Anchor::Middle => "middle",
            Anchor::End => "end",
        };
        writeln!(
            self.buf,
            r#"<text transform="translate({x:.2},{y:.2}) rotate({rotate})" font-family="Arial" font-size="{FONT_SIZE}" text-anchor="{anchor}" fill="black">{}</text>"#,
            escape(text)
        )
        .unwrap();
    }

    fn begin_clip(&mut self, id: &str, r: Rect) {
        writeln!(
            self.buf,
            r#"<clipPath id="{id}"><rect x="{:.2}" y="{:.2}" width="{:.2}" height="{:.2}"/></clipPath>
<g clip-path="url(#{id})">"#,
            r.x, r.y, r.width, r.height
        )
        .unwrap();
    }

    fn end_clip(&mut self) {
        self.buf.push_str("</g>\n");
    }
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}
