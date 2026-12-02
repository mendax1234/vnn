/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    conv6_res_agu
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Channel-major result addresses for parallel output lanes.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module conv6_res_agu #(
        parameter ADDR_WIDTH    = 13,
        parameter OC_DIM        = 128,
        parameter OUTPUT_UNROLL = 2,
        parameter IN_H          = 8,
        parameter IN_W          = 8
    ) (
        // Coordinates
        input [$clog2(OC_DIM / OUTPUT_UNROLL) - 1:0] oc,
        input [$clog2(IN_H) - 1:0]                   row,
        input [$clog2(IN_W) - 1:0]                   col,

        // Result Memory
        output [ADDR_WIDTH - 1:0] RES_write_address_0,
        output [ADDR_WIDTH - 1:0] RES_write_address_1
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Address Calculation Signals
    // ---------------------------------------------------------------------------
    wire [ADDR_WIDTH - 1:0] pixel;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Address and Output Wiring --*/
    assign pixel = row * IN_W + col;

    /*-- Output --*/
    assign RES_write_address_0 = (oc * OUTPUT_UNROLL) * IN_H * IN_W + pixel;
    assign RES_write_address_1 = (oc * OUTPUT_UNROLL + 1) * IN_H * IN_W + pixel;

endmodule
