// Page layout and table helpers of the report.

#let summary = csv("/results/summary.csv", row-type: dictionary)
#let checks = csv("/results/hypotheses.csv", row-type: dictionary)

#let learned = ("residual", "gated", "online")

#let entry(controller, seconds, condition) = summary.find(r => (
  r.controller == controller
    and r.condition == condition
    and r.seconds == (if controller in learned { str(seconds) } else { "" })
))

// A number with two decimals and a true minus sign.
#let two(x) = {
  let v = calc.round(float(x), digits: 2)
  let s = str(calc.abs(v))
  if not s.contains(".") { s += "." }
  while s.split(".").at(1).len() < 2 { s += "0" }
  if v < 0 { "−" + s } else { s }
}

#let interval(mean, low, high) = [#two(mean) (#two(low), #two(high))]

#let conditions = (
  ("load 0", [0 kg]),
  ("load 0.5", [0.5 kg]),
  ("load 1", [1 kg (trained)]),
  ("load 2", [2 kg]),
  ("load 3", [3 kg]),
  ("picked up", [2 kg picked up]),
  ("dropped", [2 kg dropped]),
  ("friction doubles", [friction doubles]),
  ("faster", [faster motion]),
  ("new region", [new region]),
)

#let report(title: "", author: "", body) = {
  set document(title: title, author: author, date: none)
  set page(paper: "a4", margin: (x: 16mm, y: 17mm), columns: 2, numbering: "1")
  set columns(gutter: 6mm)
  set text(font: "Libertinus Serif", size: 10pt, lang: "en")
  set par(justify: true, leading: 0.55em, spacing: 0.55em, first-line-indent: 1em)
  set heading(numbering: "1.")
  show heading: it => block(above: 1.1em, below: 0.7em, text(size: 10.5pt, it))
  show figure.caption: set text(size: 8.5pt)
  show figure.caption: set par(first-line-indent: 0em, justify: false)
  show figure.where(kind: table): set figure.caption(position: top)
  show table: set text(size: 8.5pt)
  show table: set par(justify: false)
  set table(stroke: none, inset: (x: 4pt, y: 2.6pt))
  show bibliography: set text(size: 8.5pt)

  place(top + center, float: true, scope: "parent", clearance: 1.4em)[
    #text(size: 15pt, weight: "bold", title)
    #v(0.2em)
    #text(size: 11pt, author)
  ]
  body
}
