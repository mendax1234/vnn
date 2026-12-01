/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    memory_bram_tdp
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    True-dual-port Block RAM with read-first behavior and
--                 three-cycle synchronous read latency on both ports.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module memory_bram_tdp #(
        parameter width      = 16,
        parameter depth_bits = 14
    ) (
        input                       clk,

        // Port A Interface
        input                       port_a_enable,
        input                       port_a_write_en,
        input      [depth_bits-1:0] port_a_address,
        input      [width-1:0]      port_a_data_in,
        output reg [width-1:0]      port_a_data_out,

        // Port B Interface
        input                       port_b_enable,
        input                       port_b_write_en,
        input      [depth_bits-1:0] port_b_address,
        input      [width-1:0]      port_b_data_in,
        output reg [width-1:0]      port_b_data_out
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // True-Dual-Port Block RAM Storage
    // ---------------------------------------------------------------------------
    (* ram_style = "block" *)
    reg     [width-1:0] RAM [0:(2**depth_bits)-1]; // Inferred TDP BRAM array
    integer             i;                         // Simulation initialization loop index

    // ---------------------------------------------------------------------------
    // Read Pipeline Registers (3-Cycle Latency)
    // ---------------------------------------------------------------------------
    reg [width-1:0] port_a_data_reg1; // Port A cycle 1 BRAM output register
    reg [width-1:0] port_a_data_reg2; // Port A cycle 2 pipeline register
    reg [width-1:0] port_b_data_reg1; // Port B cycle 1 BRAM output register
    reg [width-1:0] port_b_data_reg2; // Port B cycle 2 pipeline register

    // ===========================================================================
    // MEMORY READ / WRITE LOGIC
    // ===========================================================================

    /*-- Simulation Initialization --*/
    // Optional for synthesis, recommended for Vivado simulation to prevent 'X'
    // states on unwritten addresses.
    initial begin
        for (i = 0; i < 2**depth_bits; i = i + 1)
            RAM[i] = 0;
    end

    /*-- Port A: Read-First Synchronous Access (Cycle 1) --*/
    always @(posedge clk) begin
        if (port_a_enable) begin
            if (port_a_write_en) begin
                RAM[port_a_address] <= port_a_data_in;
            end
            // Read happens regardless of write (Read-First behavior)
            port_a_data_reg1 <= RAM[port_a_address];
        end
    end

    /*-- Port A: Output Pipeline Registers (Cycles 2 & 3) --*/
    always @(posedge clk) begin
        port_a_data_reg2 <= port_a_data_reg1;
        port_a_data_out  <= port_a_data_reg2;
    end

    /*-- Port B: Read-First Synchronous Access (Cycle 1) --*/
    always @(posedge clk) begin
        if (port_b_enable) begin
            if (port_b_write_en) begin
                RAM[port_b_address] <= port_b_data_in;
            end
            // Read happens regardless of write (Read-First behavior)
            port_b_data_reg1 <= RAM[port_b_address];
        end
    end

    /*-- Port B: Output Pipeline Registers (Cycles 2 & 3) --*/
    always @(posedge clk) begin
        port_b_data_reg2 <= port_b_data_reg1;
        port_b_data_out  <= port_b_data_reg2;
    end

endmodule
