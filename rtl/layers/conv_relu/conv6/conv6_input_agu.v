/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    conv6_input_agu
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Input address generation and padding bounds for conv6.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module conv6_input_agu #(
        parameter ADDR_WIDTH = 7,
        parameter IN_H       = 8,
        parameter IN_W       = 8,
        parameter K          = 3,
        parameter PAD        = 1,
        parameter IC_GROUPS  = 2
    ) (
        // Coordinates
        input [$clog2(IC_GROUPS) - 1:0] ic_group,
        input [$clog2(IN_H) - 1:0]      row,
        input [$clog2(IN_W) - 1:0]      col,
        input [$clog2(K) - 1:0]         k_row,
        input [$clog2(K) - 1:0]         k_col,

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
    wire signed [ROW_W - 1:0]      input_row;
    wire signed [COL_W - 1:0]      input_col;
    wire        [ADDR_WIDTH - 1:0] group_offset;
    wire        [ADDR_WIDTH - 1:0] row_offset;
    wire        [ADDR_WIDTH - 1:0] col_offset;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Address and Output Wiring --*/
    assign input_row = $signed({1'b0, row}) + $signed({1'b0, k_row}) - PAD;
    assign input_col = $signed({1'b0, col}) + $signed({1'b0, k_col}) - PAD;
    assign group_offset = ic_group * (IN_H * IN_W);
    assign row_offset = input_row * IN_W;
    assign col_offset = input_col;

    /*-- Interface and Address Wiring --*/
    assign A_read_address = out_of_bounds ? {ADDR_WIDTH {1'b0}} : group_offset + row_offset + col_offset;
    assign out_of_bounds = (input_row < 0) || (input_row >= IN_H) || (input_col < 0) || (input_col >= IN_W);

endmodule
