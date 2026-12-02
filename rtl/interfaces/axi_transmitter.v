/*
----------------------------------------------------------------------------------
-- Company:        National University of Singapore
-- Engineer:       Zhu Wenbo
--
-- Module Name:    axi_transmitter
-- Project Name:   VNN (Verilog Neural Network)
-- Target Devices: AMD Kria KV260 Vision AI Starter Kit
-- Description:    AXI-Stream master transmitter for CNN inference outputs.
--                 Reads result words from the upstream ping-pong buffer and
--                 streams NUM_OUTPUT_WORDS per image across NUM_IMAGES frames,
--                 asserting TLAST on the final word of each batch.
--
-- License:        MIT License
----------------------------------------------------------------------------------
*/

`timescale 1ns / 1ps

module axi_transmitter #(
        parameter NUM_OUTPUT_WORDS = 10,  // Output words streamed per image
        parameter NUM_IMAGES       = 100, // Images per inference batch

        // Set for an asynchronous LUTRAM source. The default preserves the
        // original transmitter contract used by the Version 1 design.
        parameter LUTRAM_INPUT     = 0
    ) (
        input  wire        clk,
        input  wire        rst_n,

        // Upstream Ping-Pong Buffer Interface (Consumer Side)
        input  wire        buffer_ready, // HIGH when buffer has a full set of FC1 results
        output wire        read_en,
        output wire [ 3:0] read_addr,
        input  wire [15:0] read_data,
        output wire        frame_done,   // Pulses high when words are sent
        output wire        batch_done,

        // AXI-Stream Interface (Master)
        input  wire        m_axis_tready,
        output wire [15:0] m_axis_tdata,
        output wire        m_axis_tvalid,
        output wire        m_axis_tlast
    );

    // ===========================================================================
    // LOCAL PARAMETERS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // FSM State Encodings
    // ---------------------------------------------------------------------------
    localparam IDLE   = 3'b100; // Waiting for full upstream result frame
    localparam STREAM = 3'b010; // Streaming result words over AXI-Stream
    localparam DONE   = 3'b001; // Frame complete; updating batch image count

    // ===========================================================================
    // INTERNAL SIGNAL DECLARATIONS
    // ===========================================================================

    // ---------------------------------------------------------------------------
    // FSM State Registers
    // ---------------------------------------------------------------------------
    reg [2:0] state = IDLE;   // Current FSM state (one-hot)
    reg [2:0] n_state = IDLE; // Next FSM state

    // ---------------------------------------------------------------------------
    // FSM Control Signals
    // ---------------------------------------------------------------------------
    reg en_word_count;   // Increment enable for word counter
    reg clr_word_count;  // Synchronous clear for word counter
    reg en_image_count;  // Increment enable for batch image counter
    reg clr_image_count; // Synchronous clear for batch image counter

    // ---------------------------------------------------------------------------
    // Datapath Counter Registers
    // ---------------------------------------------------------------------------
    reg [ 3:0] word_count;  // Output word index within current frame
    reg [31:0] image_count; // Completed image index within current batch

    // ===========================================================================
    // DATAPATH & CONTROL LOGIC
    // ===========================================================================

    /*-- FSM State Register --*/
    always @(posedge clk) begin
        if (!rst_n) begin
            state <= IDLE;
        end
        else begin
            state <= n_state;
        end
    end

    /*-- FSM Next-State & Control Decode --*/
    always @(*) begin
        n_state = state;
        en_word_count = 1'b0;
        clr_word_count = 1'b0;
        en_image_count = 1'b0;
        clr_image_count = 1'b0;

        case (state)
            IDLE:
                begin
                    clr_word_count = 1'b1; // Keep word count at 0 until we start
                    if (buffer_ready) begin
                        n_state = STREAM;
                    end
                end

            STREAM:
                begin
                    if (m_axis_tvalid && m_axis_tready) begin
                        en_word_count = 1'b1;
                        if (word_count == NUM_OUTPUT_WORDS - 1) begin
                            n_state = DONE;
                        end
                    end
                end

            DONE:
                begin
                    // Manage the batch image count at the end of a frame
                    if (image_count == NUM_IMAGES - 1) begin
                        clr_image_count = 1'b1; // Reset for the next batch
                    end
                    else begin
                        en_image_count = 1'b1;
                    end
                    n_state = IDLE;
                end

            default:
                n_state = IDLE;
        endcase
    end

    /*-- AXI-Stream & Buffer Handshake Outputs --*/
    // An asynchronous LUTRAM must remain enabled for the entire STREAM state
    // so TDATA stays stable while TVALID is high and TREADY is low. Other
    // memories retain the original ready-qualified read-enable behaviour.
    assign read_en = (state == STREAM) &&
                     (LUTRAM_INPUT || m_axis_tready);
    assign read_addr = word_count;
    assign m_axis_tdata = read_data;
    assign m_axis_tvalid = (state == STREAM);

    // Assert TLAST only on the last word of the LAST image in the batch
    assign m_axis_tlast = (state == STREAM) &&
                          (word_count == NUM_OUTPUT_WORDS - 1) &&
                          (image_count == NUM_IMAGES - 1);

    // Handshake indicators to upstream buffer / top module
    assign frame_done = (state == DONE);
    assign batch_done = (state == DONE) && (image_count == NUM_IMAGES - 1);

    /*-- Output Word Counter --*/
    always @(posedge clk) begin
        if (!rst_n || clr_word_count) begin
            word_count <= 0;
        end
        else if (en_word_count) begin
            word_count <= word_count + 1;
        end
    end

    /*-- Batch Image Counter --*/
    always @(posedge clk) begin
        if (!rst_n || clr_image_count) begin
            image_count <= 0;
        end
        else if (en_image_count) begin
            image_count <= image_count + 1;
        end
    end

endmodule
