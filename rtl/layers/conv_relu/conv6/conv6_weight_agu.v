/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    conv6_weight_agu
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Weight addresses from output-channel and kernel coordinates.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module conv6_weight_agu #(
        parameter ADDR_WIDTH    = 11,
        parameter OC_DIM        = 128,
        parameter OUTPUT_UNROLL = 2,
        parameter K             = 3,
        parameter IC_GROUPS     = 2
    ) (
        // Coordinates
        input [$clog2(OC_DIM / OUTPUT_UNROLL) - 1:0] oc,
        input [$clog2(IC_GROUPS) - 1:0]              ic_group,
        input [$clog2(K) - 1:0]                      k_row,
        input [$clog2(K) - 1:0]                      k_col,

        // Weight Memory
        output [ADDR_WIDTH - 1:0] B_read_address
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Parameters
    // ---------------------------------------------------------------------------
    localparam WEIGHTS_PER_KERNEL = K * K;

    // ---------------------------------------------------------------------------
    // Address Calculation Signals
    // ---------------------------------------------------------------------------
    wire [ADDR_WIDTH - 1:0] channel_group;
    wire [ADDR_WIDTH - 1:0] group_offset;
    wire [ADDR_WIDTH - 1:0] kernel_offset;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Address and Output Wiring --*/
    assign channel_group = oc * IC_GROUPS + ic_group;
    assign group_offset = channel_group * WEIGHTS_PER_KERNEL;
    assign kernel_offset = k_row * K + k_col;

    /*-- Interface and Address Wiring --*/
    assign B_read_address = group_offset + kernel_offset;

endmodule
