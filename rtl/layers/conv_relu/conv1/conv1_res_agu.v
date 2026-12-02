/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    conv1_res_agu
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Channel-major result addresses for parallel output lanes.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module conv1_res_agu #(
        parameter ADDR_WIDTH    = 14,
        parameter OC_DIM        = 16,
        parameter IN_H          = 32,
        parameter IN_W          = 32,
        parameter OUTPUT_UNROLL = 4
    ) (
        // Coordinates
        input [$clog2(OC_DIM / OUTPUT_UNROLL) - 1:0] oc,
        input [$clog2(IN_H) - 1:0]                   row,
        input [$clog2(IN_W) - 1:0]                   col,

        // Result Memory
        output [ADDR_WIDTH - 1:0] RES_write_address_0,
        output [ADDR_WIDTH - 1:0] RES_write_address_1,
        output [ADDR_WIDTH - 1:0] RES_write_address_2,
        output [ADDR_WIDTH - 1:0] RES_write_address_3
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Address Calculation Signals
    // ---------------------------------------------------------------------------
    wire [ADDR_WIDTH - 1:0] spatial_offset;
    wire [ADDR_WIDTH - 1:0] ch_0_offset;
    wire [ADDR_WIDTH - 1:0] ch_1_offset;
    wire [ADDR_WIDTH - 1:0] ch_2_offset;
    wire [ADDR_WIDTH - 1:0] ch_3_offset;

    // ===========================================================================
    // FUNCTIONAL LOGIC
    // ===========================================================================

    /*-- Address and Output Wiring --*/
    assign spatial_offset = (row * IN_W) + col;
    assign ch_0_offset = ((oc * OUTPUT_UNROLL) + 0) * (IN_H * IN_W);
    assign ch_1_offset = ((oc * OUTPUT_UNROLL) + 1) * (IN_H * IN_W);
    assign ch_2_offset = ((oc * OUTPUT_UNROLL) + 2) * (IN_H * IN_W);
    assign ch_3_offset = ((oc * OUTPUT_UNROLL) + 3) * (IN_H * IN_W);

    /*-- Output --*/
    assign RES_write_address_0 = ch_0_offset + spatial_offset;
    assign RES_write_address_1 = ch_1_offset + spatial_offset;
    assign RES_write_address_2 = ch_2_offset + spatial_offset;
    assign RES_write_address_3 = ch_3_offset + spatial_offset;

endmodule
