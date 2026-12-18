//! The formats a Network graph can be written in.

/// The Cytoscape JSON format, also available as `Network.cytoscape`.
pub const cytoscape = @import("cytoscape.zig");
/// The GraphViz DOT format, also available as `Network.dot`.
pub const dot = @import("dot.zig");

/// Style options for `Network.cytoscape.writeWithStyle`.
pub const CytoscapeStyleOptions = cytoscape.CytoscapeStyleOptions;
/// The style of one kind of Cytoscape graph element.
pub const ElementStyle = cytoscape.ElementStyle;
/// A named Cytoscape style or layout property.
pub const StyleProperty = cytoscape.StyleProperty;
/// A Cytoscape style or layout property value.
pub const StyleValue = cytoscape.StyleValue;
/// The default Cytoscape node style.
pub const default_node_style = cytoscape.default_node_style;
/// The default Cytoscape edge style.
pub const default_edge_style = cytoscape.default_edge_style;
/// The default Cytoscape layout.
pub const default_layout = cytoscape.default_layout;
/// The default Cytoscape style options.
pub const default_style_options = cytoscape.default_style_options;

test {
    _ = cytoscape;
    _ = dot;
}
