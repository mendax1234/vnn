/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    conv2_input_agu
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Input address generation and padding bounds for conv2.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module conv2_input_agu #(
        parameter ADDR_WIDTH = 8,
        parameter IN_H       = 16,
        parameter IN_W       = 16,
        parameter K          = 3,
        parameter PAD        = 1
    ) (
        // Coordinates
        input [$clog2(IN_H) - 1:0] row,
        input [$clog2(IN_W) - 1:0] col,
        input [$clog2(K) - 1:0]    k_row,
        input [$clog2(K) - 1:0]    k_col,

        // Input Memory
        output [ADDR_WIDTH - 1:0] A_read_address,

        // Generated Address and Bounds
        output out_of_bounds
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Parameters
    // ---------------------------------------------------------------------------
    localparam ROW_W = $clog2(IN_H) + 2;
    localparam COL_W = $clog2(IN_W) + 2;

    // ---------------------------------------------------------------------------
    // Address Calculation Signals
    // ---------------------------------------------------------------------------
    wire signed [ROW_W - 1:0]      v_row;
    wire signed [COL_W - 1:0]      v_col;
    wire        [ADDR_WIDTH - 1:0] row_offset;
    wire        [ADDR_WIDTH - 1:0] col_offset;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Address and Output Wiring --*/
    assign v_row = $signed({1'b0, row}) + $signed({1'b0, k_row}) - PAD;
    assign v_col = $signed({1'b0, col}) + $signed({1'b0, k_col}) - PAD;
    assign row_offset = v_row * IN_W;
    assign col_offset = v_col;

    /*-- Interface and Address Wiring --*/
    assign A_read_address = out_of_bounds ? {ADDR_WIDTH {1'b0}} : (row_offset + col_offset);
    assign out_of_bounds = (v_row < 0) || (v_row >= IN_H) || (v_col < 0) || (v_col >= IN_W);

endmodule
