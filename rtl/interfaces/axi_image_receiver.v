/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    axi_image_receiver
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    AXI-Stream slave receiver for 32x32 RGB (3,072-word CHW)
--                 input images. Demultiplexes incoming pixels across three
--                 channel banks in the downstream ping-pong buffer and asserts
--                 frame_done on the final pixel handshake.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module axi_image_receiver (
        input  wire        clk,
        input  wire        rst_n,

        // AXI-Stream Interface
        output wire        s_axis_tready,
        input  wire [15:0] s_axis_tdata,
        input  wire        s_axis_tvalid,

        // Downstream Ping-Pong Buffer Interface (Producer Side)
        input  wire        buffer_ready, // High if buffers have an empty bank
        output wire        write_en_a0,
        output wire        write_en_a1,
        output wire        write_en_a2,
        output wire [ 9:0] write_addr,   // Per-channel pixel address (0..1023)
        output wire [15:0] write_data,
        output wire        frame_done    // Pulses high when image is fully loaded
    );

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // Pixel Counter & Handshake Signals
    // ---------------------------------------------------------------------------
    reg  [11:0] pixel_count; // Current pixel index within 3,072-word CHW frame
    wire        handshake;   // Asserted on valid AXI-Stream slave transfer

    // ===========================================================================
    // DATAPATH & CONTROL LOGIC
    // ===========================================================================

    /*-- Stream Handshake & Input Routing --*/
    // Accept pixel transfers whenever the downstream ping-pong buffer has space
    assign handshake = s_axis_tvalid && s_axis_tready;
    assign s_axis_tready = buffer_ready;
    assign write_data = s_axis_tdata;

    /*-- Channel Demultiplexing & Address Generation --*/
    // Lower 10 counter bits wrap back to 0 at channel boundaries (1024 and 2048)
    assign write_addr = pixel_count[9:0];
    assign write_en_a0 = handshake && (pixel_count < 12'd1024);
    assign write_en_a1 = handshake && (pixel_count >= 12'd1024) && (pixel_count < 12'd2048);
    assign write_en_a2 = handshake && (pixel_count >= 12'd2048);

    // Pulse frame_done on the exact cycle the 3072nd pixel is written
    assign frame_done = handshake && (pixel_count == 12'd3071);

    /*-- Pixel Counter --*/
    always @(posedge clk) begin
        if (!rst_n) begin
            pixel_count <= 12'd0;
        end
        else if (handshake) begin
            if (pixel_count == 12'd3071)
                pixel_count <= 12'd0; // Reset for the next image
            else
                pixel_count <= pixel_count + 1'b1;
        end
    end

endmodule
