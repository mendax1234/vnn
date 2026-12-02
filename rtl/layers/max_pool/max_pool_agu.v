/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    maxpool_agu
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Input addresses for channel-major 2x2, stride-2 max pooling.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module maxpool_agu #(
        parameter ADDR_WIDTH = 14,
        parameter C_DIM      = 16,
        parameter IN_H       = 32,
        parameter IN_W       = 32
    ) (
        // Coordinates
        input [$clog2(C_DIM) - 1:0]    c,
        input [$clog2(IN_H / 2) - 1:0] oh,
        input [$clog2(IN_W / 2) - 1:0] ow,
        input                          kh,
        input                          kw,

        // Generated Address and Bounds
        output [ADDR_WIDTH - 1:0] read_address
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Address Calculation Signals
    // ---------------------------------------------------------------------------
    wire [$clog2(IN_H) - 1:0] ih;
    wire [$clog2(IN_W) - 1:0] iw;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Address and Output Wiring --*/
    assign ih = (oh << 1) + kh;
    assign iw = (ow << 1) + kw;

    /*-- Interface and Address Wiring --*/
    // Flatten the channel and spatial coordinates into a channel-major address.
    assign read_address = (c * IN_H * IN_W) + (ih * IN_W) + iw;

endmodule
