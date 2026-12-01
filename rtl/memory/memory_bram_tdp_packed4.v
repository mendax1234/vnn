/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    memory_bram_tdp_packed4
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Four logical 16-bit banks packed into one true-dual-port
--                 BRAM36. Port A (lower address half) holds lanes 0-1 and
--                 Port B (upper address half) holds lanes 2-3, producing four
--                 weights per cycle with three-cycle registered read latency.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module memory_bram_tdp_packed4 #(
        parameter width      = 16,
        parameter depth_bits = 8
    ) (
        input                    clk,
        input  [3:0]             write_en,
        input  [depth_bits-1:0]  write_address,
        input  [width-1:0]       write_data_in,
        input                    read_en,
        input  [depth_bits-1:0]  read_address,
        output [(4*width)-1:0]   read_data_out
    );

    // ===========================================================================
    // LOCAL PARAMETERS
    // ===========================================================================
    localparam PORT_WIDTH = 2 * width; // Two packed weights per physical BRAM port

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Packed True-Dual-Port Block RAM Storage & Port Addressing
    // ---------------------------------------------------------------------------
    (* ram_style = "block" *)
    reg  [PORT_WIDTH-1:0] RAM [0:(2**(depth_bits+1))-1]; // Shared lower/upper-half BRAM
    wire                  port_a_write;                  // Write active on lane 0 or 1
    wire                  port_b_write;                  // Write active on lane 2 or 3
    wire [depth_bits:0]   port_a_address;                // Port A address (MSB = 0)
    wire [depth_bits:0]   port_b_address;                // Port B address (MSB = 1)

    // ---------------------------------------------------------------------------
    // Read Pipeline Registers (3-Cycle Latency)
    // ---------------------------------------------------------------------------
    reg [PORT_WIDTH-1:0] port_a_data_reg1; // Port A cycle 1 BRAM output register
    reg [PORT_WIDTH-1:0] port_a_data_reg2; // Port A cycle 2 pipeline register
    reg [PORT_WIDTH-1:0] port_a_data_out;  // Port A cycle 3 registered output
    reg [PORT_WIDTH-1:0] port_b_data_reg1; // Port B cycle 1 BRAM output register
    reg [PORT_WIDTH-1:0] port_b_data_reg2; // Port B cycle 2 pipeline register
    reg [PORT_WIDTH-1:0] port_b_data_out;  // Port B cycle 3 registered output

    // ===========================================================================
    // MEMORY READ / WRITE LOGIC
    // ===========================================================================

    /*-- Port Write Qualifiers, Addressing & Output Packing --*/
    assign port_a_write   = |write_en[1:0];
    assign port_b_write   = |write_en[3:2];
    assign port_a_address = port_a_write ? {1'b0, write_address} : {1'b0, read_address};
    assign port_b_address = port_b_write ? {1'b1, write_address} : {1'b1, read_address};
    assign read_data_out  = {port_b_data_out, port_a_data_out};

    /*-- TDP Port A: Logical Lanes 0 and 1 (Cycle 1) --*/
    always @(posedge clk) begin
        if (port_a_write || read_en) begin
            if (write_en[0])
                RAM[port_a_address][width-1:0] <= write_data_in;
            if (write_en[1])
                RAM[port_a_address][2*width-1:width] <= write_data_in;
            port_a_data_reg1 <= RAM[port_a_address];
        end
    end

    /*-- TDP Port A: Output Pipeline Registers (Cycles 2 & 3) --*/
    always @(posedge clk) begin
        port_a_data_reg2 <= port_a_data_reg1;
        port_a_data_out  <= port_a_data_reg2;
    end

    /*-- TDP Port B: Logical Lanes 2 and 3 in Upper Address Half (Cycle 1) --*/
    always @(posedge clk) begin
        if (port_b_write || read_en) begin
            if (write_en[2])
                RAM[port_b_address][width-1:0] <= write_data_in;
            if (write_en[3])
                RAM[port_b_address][2*width-1:width] <= write_data_in;
            port_b_data_reg1 <= RAM[port_b_address];
        end
    end

    /*-- TDP Port B: Output Pipeline Registers (Cycles 2 & 3) --*/
    always @(posedge clk) begin
        port_b_data_reg2 <= port_b_data_reg1;
        port_b_data_out  <= port_b_data_reg2;
    end

endmodule
