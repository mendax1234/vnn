/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    memory_RAM
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Single-port Block RAM with three-cycle synchronous read
--                 latency using the Vivado BRAM inference template.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module memory_RAM #(
        parameter width      = 8, // Number of bits per location
        parameter depth_bits = 2  // Number of address bits (depth = 2**depth_bits)
    ) (
        input                       clk,
        input                       write_en,
        input      [depth_bits-1:0] write_address,
        input      [width-1:0]      write_data_in,
        input                       read_en,
        input      [depth_bits-1:0] read_address,
        output reg [width-1:0]      read_data_out
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Block RAM Storage & Control Signals
    // ---------------------------------------------------------------------------
    (* ram_style = "block" *)
    reg  [width-1:0]      RAM [0:2**depth_bits-1]; // Inferred BRAM array
    wire [depth_bits-1:0] address;                 // Shared read/write RAM address
    wire                  enable;                  // Combined BRAM clock enable

    // ---------------------------------------------------------------------------
    // Read Output Pipeline Registers (3-Cycle Latency)
    // ---------------------------------------------------------------------------
    reg [width-1:0] read_data_reg1; // Cycle 1 BRAM output register
    reg [width-1:0] read_data_reg2; // Cycle 2 pipeline register

    // ===========================================================================
    // MEMORY READ / WRITE LOGIC
    // ===========================================================================

    /*-- Address & Enable Multiplexing (Vivado Template Form) --*/
    // Converts external signals to the single-enable, shared-address form used
    // in the Vivado synthesis manual BRAM template.
    assign enable  = read_en | write_en;
    assign address = write_en ? write_address : read_address;

    /*-- Cycle 1: Synchronous Write / Read --*/
    always @(posedge clk) begin
        if (enable) begin
            if (write_en)
                RAM[address] <= write_data_in;
            else
                read_data_reg1 <= RAM[address];
        end
    end

    /*-- Cycles 2 & 3: Output Pipeline Registers --*/
    always @(posedge clk) begin
        read_data_reg2 <= read_data_reg1;
        read_data_out  <= read_data_reg2;
    end

endmodule
