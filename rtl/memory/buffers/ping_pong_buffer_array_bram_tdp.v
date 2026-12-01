/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    ping_pong_buffer_array_bram_tdp
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    Channel-partitioned ping-pong buffer implemented with one
--                 true-dual-port BRAM per channel. Ping and pong frames occupy
--                 the two address halves of one physical memory (Port A for
--                 producer writes, Port B for consumer reads with 3-cycle latency).
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module ping_pong_buffer_array_bram_tdp #(
        parameter DATA_WIDTH   = 16,
        parameter DEPTH_BITS   = 10,
        parameter NUM_CHANNELS = 3
    ) (
        input  wire                               clk,
        input  wire                               rst,

        // Producer Interface
        input  wire [NUM_CHANNELS-1:0]            producer_write_en_bus,
        input  wire [DEPTH_BITS-1:0]              producer_write_addr,
        input  wire [DATA_WIDTH-1:0]              producer_write_data,
        input  wire                               producer_frame_done,
        output wire                               producer_ready,

        // Consumer Interface
        input  wire                               consumer_read_en,
        input  wire [DEPTH_BITS-1:0]              consumer_read_addr,
        output wire [NUM_CHANNELS*DATA_WIDTH-1:0] consumer_read_data_bus,
        input  wire                               consumer_frame_done,
        output wire                               consumer_ready
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Buffer Bank Handshake & Physical Addressing Signals
    // ---------------------------------------------------------------------------
    reg                   bank0_full;          // Lower address half holds unread frame
    reg                   bank1_full;          // Upper address half holds unread frame
    reg                   write_bank_sel;      // Active producer write half (0 or 1)
    reg                   read_bank_sel;       // Active consumer read half (0 or 1)
    wire [DEPTH_BITS:0]   physical_write_addr; // Write address with bank MSB
    wire [DEPTH_BITS:0]   physical_read_addr;  // Read address with bank MSB

    // ---------------------------------------------------------------------------
    // Generate Loop Variables
    // ---------------------------------------------------------------------------
    genvar channel; // Channel memory index (0..NUM_CHANNELS-1)

    // ===========================================================================
    // DATAPATH & CONTROL LOGIC
    // ===========================================================================

    /*-- Handshake Ready & Physical Frame Addressing --*/
    assign producer_ready      = write_bank_sel ? ~bank1_full : ~bank0_full;
    assign consumer_ready      = read_bank_sel  ?  bank1_full :  bank0_full;
    assign physical_write_addr = {write_bank_sel, producer_write_addr};
    assign physical_read_addr  = {read_bank_sel, consumer_read_addr};

    /*-- Ping-Pong Bank State & Selector Control --*/
    always @(posedge clk) begin
        if (rst) begin
            bank0_full     <= 1'b0;
            bank1_full     <= 1'b0;
            write_bank_sel <= 1'b0;
            read_bank_sel  <= 1'b0;
        end
        else begin
            if (producer_frame_done && producer_ready) begin
                if (write_bank_sel)
                    bank1_full <= 1'b1;
                else
                    bank0_full <= 1'b1;
                write_bank_sel <= ~write_bank_sel;
            end

            if (consumer_frame_done && consumer_ready) begin
                if (read_bank_sel)
                    bank1_full <= 1'b0;
                else
                    bank0_full <= 1'b0;
                read_bank_sel <= ~read_bank_sel;
            end
        end
    end

    // ===========================================================================
    // MODULE INSTANTIATIONS
    // ===========================================================================
    generate
        for (channel = 0; channel < NUM_CHANNELS; channel = channel + 1) begin : CHANNEL_MEMORIES
            wire [DATA_WIDTH-1:0] read_data; // Port B read output for channel

            memory_bram_tdp #(
                                .width      (DATA_WIDTH),
                                .depth_bits (DEPTH_BITS + 1)
                            ) channel_ram (
                                .clk             (clk),

                                // Port A (Producer Write)
                                .port_a_enable   (producer_write_en_bus[channel] && producer_ready),
                                .port_a_write_en (producer_write_en_bus[channel] && producer_ready),
                                .port_a_address  (physical_write_addr),
                                .port_a_data_in  (producer_write_data),

                                // Explicitly Unconnected Outputs
                                .port_a_data_out (),

                                // Port B (Consumer Read)
                                .port_b_enable   (consumer_read_en && consumer_ready),
                                .port_b_write_en (1'b0),
                                .port_b_address  (physical_read_addr),
                                .port_b_data_in  ({DATA_WIDTH{1'b0}}),
                                .port_b_data_out (read_data)
                            );

            assign consumer_read_data_bus[channel*DATA_WIDTH +: DATA_WIDTH] = read_data;
        end
    endgenerate

endmodule
