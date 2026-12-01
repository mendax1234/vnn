/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    memory_lutram
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Distributed RAM (LUTRAM) with synchronous write and
--                 enable-gated asynchronous combinational read.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module memory_lutram #(
        parameter width      = 8, // Number of bits per location
        parameter depth_bits = 2  // Number of address bits (depth = 2**depth_bits)
    ) (
        input                   clk,
        input                   write_en,
        input  [depth_bits-1:0] write_address,
        input  [width-1:0]      write_data_in,
        input                   read_en,
        input  [depth_bits-1:0] read_address,
        output [width-1:0]      read_data_out  // Combinational async read output
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Distributed RAM Storage
    // ---------------------------------------------------------------------------
    (* ram_style = "distributed" *)
    reg [width-1:0] RAM [0:(2**depth_bits)-1]; // Inferred LUTRAM array

    // ===========================================================================
    // MEMORY READ / WRITE LOGIC
    // ===========================================================================

    /*-- Synchronous Write --*/
    always @(posedge clk) begin
        if (write_en) begin
            RAM[write_address] <= write_data_in;
        end
    end

    /*-- Asynchronous Read --*/
    assign read_data_out = read_en ? RAM[read_address] : {width{1'b0}};

endmodule
