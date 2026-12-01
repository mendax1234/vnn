/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    memory_URAM
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Single-port UltraRAM with one-cycle synchronous read output
--                 using the Vivado UltraRAM inference template.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module memory_URAM #(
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
    // UltraRAM Storage & Control Signals
    // ---------------------------------------------------------------------------
    // Force Vivado to map this array to UltraRAM instead of Block RAM.
    (* ram_style = "ultra" *)
    reg  [width-1:0]      RAM [0:2**depth_bits-1]; // Inferred UltraRAM array
    wire [depth_bits-1:0] address;                 // Shared read/write RAM address
    wire                  enable;                  // Combined UltraRAM clock enable

    // ===========================================================================
    // MEMORY READ / WRITE LOGIC
    // ===========================================================================

    /*-- Address & Enable Multiplexing (Vivado Template Form) --*/
    // Converts external signals to the single-enable, shared-address form used
    // in the Vivado synthesis manual UltraRAM template.
    assign enable  = read_en | write_en;
    assign address = write_en ? write_address : read_address;

    /*-- Synchronous Write / Read --*/
    always @(posedge clk) begin
        if (enable) begin
            if (write_en)
                RAM[address] <= write_data_in;
            else
                read_data_out <= RAM[address];
        end
    end

endmodule
